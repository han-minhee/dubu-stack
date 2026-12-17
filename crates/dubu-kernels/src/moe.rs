use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use dubu_core::DType;
use half::f16;

use crate::activation::tanh_safe;
use crate::backend::{GpuBuffer, UmaDevice};
use crate::deltanet::shuffle_sum_16;
use crate::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};
use crate::gemv::q8_0_q8_1_vec4_dot_acc;
use crate::uma_quant_kernels::{
    rp_dp4a_grid, spread_1bit_x4, spread_2bit_x4, unpack_ue5m3, uprog24_dot4, uprog24_draft_u8x4,
    uprog24_u8x4,
};

pub(crate) fn should_use_wmma_grouped_moe(
    dev: &UmaDevice,
    batch: usize,
    n_experts: usize,
    k_used: usize,
) -> bool {
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let env = *OVERRIDE.get_or_init(|| {
        match std::env::var("UMA_MOE_WMMA").ok().as_deref().map(str::trim) {
            Some("1") => Some(true),
            Some("0") => Some(false),
            _ => None,
        }
    });
    if let Some(forced) = env {
        return forced;
    }
    dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 48 * 1024
        && batch >= 32
        && batch.saturating_mul(k_used) >= n_experts.saturating_mul(24).max(64)
}

const MAX_EXPERTS_GPU: usize = 512;
const MAX_TOPK_GPU: usize = 32;
const MAX_PLANES: usize = 16;

/// 100% GPU MoE top-k softmax + optional renorm + scaling (`batch` WGs, `CubeDim::new_1d(256)`).
/// Avoids CPU synchronization/readback for MoE routing in both decode and prefill.
#[cube(launch_unchecked)]
fn moe_topk_softmax_kernel(
    logits: &[f32],
    top_idx: &mut [u32],
    top_w: &mut [f32],
    shared_gate_out: &mut [f32],
    n_experts: u32,
    logits_stride: u32,
    k_used: u32,
    weight_scale: f32,
    tail_skip_ratio: f32,
    #[comptime] renorm: bool,
    #[comptime] write_shared_gate: bool,
) {
    let t = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let n_exp = n_experts as usize;
    let k_u = k_used as usize;
    let row_off = t * (logits_stride as usize);

    let mut sh_probs = Shared::<[f32]>::new_slice(MAX_EXPERTS_GPU);
    let mut sh_red = Shared::<[f32]>::new_slice(MAX_PLANES);

    let mut local_max = f32::new(-1.0e30_f32);
    let mut e = tid;
    while e < n_exp {
        let v = logits[row_off + e];
        sh_probs[e] = v;
        local_max = f32::max(local_max, v);
        e += cdim;
    }
    let pmax = plane_max(local_max);
    if UNIT_POS_PLANE == 0u32 {
        sh_red[PLANE_POS as usize] = pmax;
    }
    sync_cube();

    let n_planes = cdim / (PLANE_DIM as usize);
    let mut row_max = f32::new(-1.0e30_f32);
    for p in 0..n_planes {
        row_max = f32::max(row_max, sh_red[p]);
    }

    let mut local_sum = 0.0f32;
    let mut e2 = tid;
    while e2 < n_exp {
        let ex = f32::exp(sh_probs[e2] - row_max);
        sh_probs[e2] = ex;
        local_sum += ex;
        e2 += cdim;
    }
    let psum = plane_sum(local_sum);
    if UNIT_POS_PLANE == 0u32 {
        sh_red[PLANE_POS as usize] = psum;
    }
    sync_cube();

    let mut row_sum = 0.0f32;
    for p in 0..n_planes {
        row_sum += sh_red[p];
    }
    let inv_sum = 1.0f32 / f32::max(row_sum, 1.0e-30_f32);
    let mut e3 = tid;
    while e3 < n_exp {
        sh_probs[e3] = sh_probs[e3] * inv_sum;
        e3 += cdim;
    }
    sync_cube();

    let mut sh_bval = Shared::<[f32]>::new_slice(256usize);
    let mut sh_bidx = Shared::<[u32]>::new_slice(256usize);
    let mut sh_pick_w = Shared::<[f32]>::new_slice(MAX_TOPK_GPU);
    let mut sh_pick_i = Shared::<[u32]>::new_slice(MAX_TOPK_GPU);

    for slot in 0..k_u {
        let mut best_v = f32::new(-1.0e30_f32);
        let mut best_i = 0u32;
        let mut ei = tid;
        while ei < n_exp {
            let v = sh_probs[ei];
            if v > best_v {
                best_v = v;
                best_i = ei as u32;
            }
            ei += cdim;
        }
        sh_bval[tid] = best_v;
        sh_bidx[tid] = best_i;
        sync_cube();

        let mut stride = cdim / 2usize;
        while stride > 0usize {
            if tid < stride {
                let rv = sh_bval[tid + stride];
                let lv = sh_bval[tid];
                let ri = sh_bidx[tid + stride];
                let li = sh_bidx[tid];
                if rv > lv || (rv == lv && ri < li) {
                    sh_bval[tid] = rv;
                    sh_bidx[tid] = ri;
                }
            }
            sync_cube();
            stride /= 2usize;
        }

        if tid == 0usize {
            let chosen_i = sh_bidx[0] as usize;
            sh_pick_i[slot] = sh_bidx[0];
            sh_pick_w[slot] = sh_bval[0];
            sh_probs[chosen_i] = f32::new(-2.0f32);
        }
        sync_cube();
    }

    if tid == 0usize {
        if tail_skip_ratio > 0.0f32 && k_u > 1usize {
            let thresh = sh_pick_w[0] * tail_skip_ratio;
            for slot in 1..k_u {
                if sh_pick_w[slot] < thresh {
                    sh_pick_w[slot] = f32::new(0.0f32);
                }
            }
        }
        let mut w_sum = 0.0f32;
        for slot in 0..k_u {
            w_sum += sh_pick_w[slot];
        }
        let scale = if renorm && k_u > 1usize {
            weight_scale / f32::max(w_sum, 1.0e-9_f32)
        } else {
            weight_scale
        };
        let out_base = t * k_u;
        for slot in 0..k_u {
            top_idx[out_base + slot] = sh_pick_i[slot];
            top_w[out_base + slot] = sh_pick_w[slot] * scale;
        }
        if write_shared_gate {
            shared_gate_out[t] = logits[row_off + n_exp];
        }
    }
}

/// Zero-barrier, zero-LDS single-Wave32 MoE top-k softmax for `n_experts <= 256` (`k_used <= 32`).
/// Each lane keeps up to 8 experts (`lane + {0,32,64,96,128,160,192,224}`) in registers and runs warp shuffles.
#[cube(launch_unchecked)]
fn moe_topk_softmax_w32_kernel(
    logits: &[f32],
    top_idx: &mut [u32],
    top_w: &mut [f32],
    shared_gate_out: &mut [f32],
    n_experts: u32,
    logits_stride: u32,
    k_used: u32,
    weight_scale: f32,
    tail_skip_ratio: f32,
    #[comptime] renorm: bool,
    #[comptime] write_shared_gate: bool,
) {
    let t = CUBE_POS_X as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_exp = n_experts as usize;
    let k_u = k_used as usize;
    let row_off = t * (logits_stride as usize);

    let i0 = lane;
    let i1 = lane + 32usize;
    let i2 = lane + 64usize;
    let i3 = lane + 96usize;
    let i4 = lane + 128usize;
    let i5 = lane + 160usize;
    let i6 = lane + 192usize;
    let i7 = lane + 224usize;

    let mut p0 = if i0 < n_exp {
        logits[row_off + i0]
    } else {
        f32::new(-1.0e30_f32)
    };
    let mut p1 = if i1 < n_exp {
        logits[row_off + i1]
    } else {
        f32::new(-1.0e30_f32)
    };
    let mut p2 = if i2 < n_exp {
        logits[row_off + i2]
    } else {
        f32::new(-1.0e30_f32)
    };
    let mut p3 = if i3 < n_exp {
        logits[row_off + i3]
    } else {
        f32::new(-1.0e30_f32)
    };
    let mut p4 = if i4 < n_exp {
        logits[row_off + i4]
    } else {
        f32::new(-1.0e30_f32)
    };
    let mut p5 = if i5 < n_exp {
        logits[row_off + i5]
    } else {
        f32::new(-1.0e30_f32)
    };
    let mut p6 = if i6 < n_exp {
        logits[row_off + i6]
    } else {
        f32::new(-1.0e30_f32)
    };
    let mut p7 = if i7 < n_exp {
        logits[row_off + i7]
    } else {
        f32::new(-1.0e30_f32)
    };

    let m01 = f32::max(p0, p1);
    let m23 = f32::max(p2, p3);
    let m45 = f32::max(p4, p5);
    let m67 = f32::max(p6, p7);
    let rmax = plane_max(f32::max(f32::max(m01, m23), f32::max(m45, m67)));

    p0 = if i0 < n_exp {
        f32::exp(p0 - rmax)
    } else {
        0.0f32
    };
    p1 = if i1 < n_exp {
        f32::exp(p1 - rmax)
    } else {
        0.0f32
    };
    p2 = if i2 < n_exp {
        f32::exp(p2 - rmax)
    } else {
        0.0f32
    };
    p3 = if i3 < n_exp {
        f32::exp(p3 - rmax)
    } else {
        0.0f32
    };
    p4 = if i4 < n_exp {
        f32::exp(p4 - rmax)
    } else {
        0.0f32
    };
    p5 = if i5 < n_exp {
        f32::exp(p5 - rmax)
    } else {
        0.0f32
    };
    p6 = if i6 < n_exp {
        f32::exp(p6 - rmax)
    } else {
        0.0f32
    };
    p7 = if i7 < n_exp {
        f32::exp(p7 - rmax)
    } else {
        0.0f32
    };

    let lsum = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
    let inv_sum = 1.0f32 / f32::max(plane_sum(lsum), 1.0e-30_f32);
    p0 = if i0 < n_exp { p0 * inv_sum } else { -2.0f32 };
    p1 = if i1 < n_exp { p1 * inv_sum } else { -2.0f32 };
    p2 = if i2 < n_exp { p2 * inv_sum } else { -2.0f32 };
    p3 = if i3 < n_exp { p3 * inv_sum } else { -2.0f32 };
    p4 = if i4 < n_exp { p4 * inv_sum } else { -2.0f32 };
    p5 = if i5 < n_exp { p5 * inv_sum } else { -2.0f32 };
    p6 = if i6 < n_exp { p6 * inv_sum } else { -2.0f32 };
    p7 = if i7 < n_exp { p7 * inv_sum } else { -2.0f32 };

    let mut pick_i = Array::<u32>::new(MAX_TOPK_GPU);
    let mut pick_w = Array::<f32>::new(MAX_TOPK_GPU);

    for slot in 0..k_u {
        let mut bv = p0;
        let mut bi = i0 as u32;
        if p1 > bv {
            bv = p1;
            bi = i1 as u32;
        }
        if p2 > bv {
            bv = p2;
            bi = i2 as u32;
        }
        if p3 > bv {
            bv = p3;
            bi = i3 as u32;
        }
        if p4 > bv {
            bv = p4;
            bi = i4 as u32;
        }
        if p5 > bv {
            bv = p5;
            bi = i5 as u32;
        }
        if p6 > bv {
            bv = p6;
            bi = i6 as u32;
        }
        if p7 > bv {
            bv = p7;
            bi = i7 as u32;
        }

        let rv16 = plane_shuffle_xor(bv, 16u32);
        let ri16 = plane_shuffle_xor(bi, 16u32);
        if rv16 > bv || (rv16 == bv && ri16 < bi) {
            bv = rv16;
            bi = ri16;
        }
        let rv8 = plane_shuffle_xor(bv, 8u32);
        let ri8 = plane_shuffle_xor(bi, 8u32);
        if rv8 > bv || (rv8 == bv && ri8 < bi) {
            bv = rv8;
            bi = ri8;
        }
        let rv4 = plane_shuffle_xor(bv, 4u32);
        let ri4 = plane_shuffle_xor(bi, 4u32);
        if rv4 > bv || (rv4 == bv && ri4 < bi) {
            bv = rv4;
            bi = ri4;
        }
        let rv2 = plane_shuffle_xor(bv, 2u32);
        let ri2 = plane_shuffle_xor(bi, 2u32);
        if rv2 > bv || (rv2 == bv && ri2 < bi) {
            bv = rv2;
            bi = ri2;
        }
        let rv1 = plane_shuffle_xor(bv, 1u32);
        let ri1 = plane_shuffle_xor(bi, 1u32);
        if rv1 > bv || (rv1 == bv && ri1 < bi) {
            bv = rv1;
            bi = ri1;
        }

        pick_i[slot] = bi;
        pick_w[slot] = bv;
        let chosen = bi as usize;
        if i0 == chosen {
            p0 = -2.0f32;
        }
        if i1 == chosen {
            p1 = -2.0f32;
        }
        if i2 == chosen {
            p2 = -2.0f32;
        }
        if i3 == chosen {
            p3 = -2.0f32;
        }
        if i4 == chosen {
            p4 = -2.0f32;
        }
        if i5 == chosen {
            p5 = -2.0f32;
        }
        if i6 == chosen {
            p6 = -2.0f32;
        }
        if i7 == chosen {
            p7 = -2.0f32;
        }
    }

    if lane == 0usize {
        if tail_skip_ratio > 0.0f32 && k_u > 1usize {
            let thresh = pick_w[0] * tail_skip_ratio;
            for slot in 1..k_u {
                if pick_w[slot] < thresh {
                    pick_w[slot] = f32::new(0.0f32);
                }
            }
        }
        let mut w_sum = 0.0f32;
        for slot in 0..k_u {
            w_sum += pick_w[slot];
        }
        let scale = if renorm && k_u > 1usize {
            weight_scale / f32::max(w_sum, 1.0e-9_f32)
        } else {
            weight_scale
        };
        let out_base = t * k_u;
        for slot in 0..k_u {
            top_idx[out_base + slot] = pick_i[slot];
            top_w[out_base + slot] = pick_w[slot] * scale;
        }
        if write_shared_gate {
            shared_gate_out[t] = logits[row_off + n_exp];
        }
    }
}

/// Zero-barrier, zero-LDS single-Wave64 MoE top-k softmax for `n_experts <= 256` (`k_used <= 32`).
/// Each lane keeps up to 4 experts (`lane + {0,64,128,192}`) in registers and runs warp shuffles.
#[cube(launch_unchecked)]
fn moe_topk_softmax_w64_kernel(
    logits: &[f32],
    top_idx: &mut [u32],
    top_w: &mut [f32],
    shared_gate_out: &mut [f32],
    n_experts: u32,
    logits_stride: u32,
    k_used: u32,
    weight_scale: f32,
    tail_skip_ratio: f32,
    #[comptime] renorm: bool,
    #[comptime] write_shared_gate: bool,
) {
    let t = CUBE_POS_X as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_exp = n_experts as usize;
    let k_u = k_used as usize;
    let row_off = t * (logits_stride as usize);

    let i0 = lane;
    let i1 = lane + 64usize;
    let i2 = lane + 128usize;
    let i3 = lane + 192usize;

    let mut p0 = if i0 < n_exp {
        logits[row_off + i0]
    } else {
        f32::new(-1.0e30_f32)
    };
    let mut p1 = if i1 < n_exp {
        logits[row_off + i1]
    } else {
        f32::new(-1.0e30_f32)
    };
    let mut p2 = if i2 < n_exp {
        logits[row_off + i2]
    } else {
        f32::new(-1.0e30_f32)
    };
    let mut p3 = if i3 < n_exp {
        logits[row_off + i3]
    } else {
        f32::new(-1.0e30_f32)
    };

    let lmax = f32::max(f32::max(p0, p1), f32::max(p2, p3));
    let rmax = plane_max(lmax);

    p0 = if i0 < n_exp {
        f32::exp(p0 - rmax)
    } else {
        0.0f32
    };
    p1 = if i1 < n_exp {
        f32::exp(p1 - rmax)
    } else {
        0.0f32
    };
    p2 = if i2 < n_exp {
        f32::exp(p2 - rmax)
    } else {
        0.0f32
    };
    p3 = if i3 < n_exp {
        f32::exp(p3 - rmax)
    } else {
        0.0f32
    };

    let rsum = plane_sum((p0 + p1) + (p2 + p3));
    let inv_sum = 1.0f32 / f32::max(rsum, 1.0e-30_f32);
    p0 = if i0 < n_exp { p0 * inv_sum } else { -2.0f32 };
    p1 = if i1 < n_exp { p1 * inv_sum } else { -2.0f32 };
    p2 = if i2 < n_exp { p2 * inv_sum } else { -2.0f32 };
    p3 = if i3 < n_exp { p3 * inv_sum } else { -2.0f32 };

    let mut pick_i = Array::<u32>::new(MAX_TOPK_GPU);
    let mut pick_w = Array::<f32>::new(MAX_TOPK_GPU);

    for slot in 0..k_u {
        let mut bv = p0;
        let mut bi = i0 as u32;
        if p1 > bv {
            bv = p1;
            bi = i1 as u32;
        }
        if p2 > bv {
            bv = p2;
            bi = i2 as u32;
        }
        if p3 > bv {
            bv = p3;
            bi = i3 as u32;
        }

        let rv32 = plane_shuffle_xor(bv, 32u32);
        let ri32 = plane_shuffle_xor(bi, 32u32);
        if rv32 > bv || (rv32 == bv && ri32 < bi) {
            bv = rv32;
            bi = ri32;
        }
        let rv16 = plane_shuffle_xor(bv, 16u32);
        let ri16 = plane_shuffle_xor(bi, 16u32);
        if rv16 > bv || (rv16 == bv && ri16 < bi) {
            bv = rv16;
            bi = ri16;
        }
        let rv8 = plane_shuffle_xor(bv, 8u32);
        let ri8 = plane_shuffle_xor(bi, 8u32);
        if rv8 > bv || (rv8 == bv && ri8 < bi) {
            bv = rv8;
            bi = ri8;
        }
        let rv4 = plane_shuffle_xor(bv, 4u32);
        let ri4 = plane_shuffle_xor(bi, 4u32);
        if rv4 > bv || (rv4 == bv && ri4 < bi) {
            bv = rv4;
            bi = ri4;
        }
        let rv2 = plane_shuffle_xor(bv, 2u32);
        let ri2 = plane_shuffle_xor(bi, 2u32);
        if rv2 > bv || (rv2 == bv && ri2 < bi) {
            bv = rv2;
            bi = ri2;
        }
        let rv1 = plane_shuffle_xor(bv, 1u32);
        let ri1 = plane_shuffle_xor(bi, 1u32);
        if rv1 > bv || (rv1 == bv && ri1 < bi) {
            bv = rv1;
            bi = ri1;
        }

        pick_i[slot] = bi;
        pick_w[slot] = bv;
        let chosen = bi as usize;
        if i0 == chosen {
            p0 = -2.0f32;
        }
        if i1 == chosen {
            p1 = -2.0f32;
        }
        if i2 == chosen {
            p2 = -2.0f32;
        }
        if i3 == chosen {
            p3 = -2.0f32;
        }
    }

    if lane == 0usize {
        if tail_skip_ratio > 0.0f32 && k_u > 1usize {
            let thresh = pick_w[0] * tail_skip_ratio;
            for slot in 1..k_u {
                if pick_w[slot] < thresh {
                    pick_w[slot] = f32::new(0.0f32);
                }
            }
        }
        let mut w_sum = 0.0f32;
        for slot in 0..k_u {
            w_sum += pick_w[slot];
        }
        let scale = if renorm && k_u > 1usize {
            weight_scale / f32::max(w_sum, 1.0e-9_f32)
        } else {
            weight_scale
        };
        let out_base = t * k_u;
        for slot in 0..k_u {
            top_idx[out_base + slot] = pick_i[slot];
            top_w[out_base + slot] = pick_w[slot] * scale;
        }
        if write_shared_gate {
            shared_gate_out[t] = logits[row_off + n_exp];
        }
    }
}

/// Fused MoE Gate + Up + SwiGLU `Q8_0 x Q8_1` (`batch <= 16` via `CUBE_POS_Z = tok`) emitting
/// quantized `Q8_1` into `act_qs[(t * k + slot) * blocks_ff + blk, ..]` and `act_sc[...]`.
/// Grid: `(d_ff / 32, k_used, batch)`, `CubeDim: (256, 1, 1)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_gate_up_swiglu_q8_0_q8_1_kernel(
    gate_qs: &[Vector<u32, Const<4>>],
    gate_scales: &[f16],
    up_qs: &[Vector<u32, Const<4>>],
    up_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    top_idx: &[u32],
    act_qs: &mut [u32],
    act_scales: &mut [f32],
    d_ff: u32,
    h: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_used: u32,
    situ_beta: f32,
    situ_linear_beta: f32,
    #[comptime] act_kind: u32,
) {
    let blk = CUBE_POS_X as usize;
    let slot = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let d_ff_u = d_ff as usize;
    let h_u = h as usize;
    let k_u = k_used as usize;
    let ex = top_idx[t * k_u + slot] as usize;

    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let plane_pos = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let blocks_per_row = h_u / 32usize;
    let blocks_ff = d_ff_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let x_vec_base = t * blocks_per_row * 2usize;
    let x_sc_base = t * blocks_per_row;
    let exp_row_base = ex * d_ff_u + blk * 32usize;

    let mut sh_act = Shared::<[f32]>::new_slice(32usize);

    let mut off = plane_pos * 2usize;
    while off < 32usize {
        let r0 = exp_row_base + off;
        let r1 = r0 + 1usize;
        let mut sg0 = 0.0f32;
        let mut su0 = 0.0f32;
        let mut sg1 = 0.0f32;
        let mut su1 = 0.0f32;

        let mut b = lane;
        while b < blocks_per_row {
            let qb = b * 2usize;
            let xq_lo = x_qs[x_vec_base + qb];
            let xq_hi = x_qs[x_vec_base + qb + 1usize];
            let xd = x_scales[x_sc_base + b];

            let p0 = r0 * vec4s_stride + qb;
            let p1 = r1 * vec4s_stride + qb;

            let qg0_lo = gate_qs[p0];
            let qg0_hi = gate_qs[p0 + 1usize];
            let dg0 = f32::cast_from(gate_scales[r0 * spr_f16 + b]);
            let qu0_lo = up_qs[p0];
            let qu0_hi = up_qs[p0 + 1usize];
            let du0 = f32::cast_from(up_scales[r0 * spr_f16 + b]);

            let qg1_lo = gate_qs[p1];
            let qg1_hi = gate_qs[p1 + 1usize];
            let dg1 = f32::cast_from(gate_scales[r1 * spr_f16 + b]);
            let qu1_lo = up_qs[p1];
            let qu1_hi = up_qs[p1 + 1usize];
            let du1 = f32::cast_from(up_scales[r1 * spr_f16 + b]);

            let dot_g0 =
                q8_0_q8_1_vec4_dot_acc(qg0_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qg0_lo, xq_lo, 0i32));
            let dot_u0 =
                q8_0_q8_1_vec4_dot_acc(qu0_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qu0_lo, xq_lo, 0i32));
            let dot_g1 =
                q8_0_q8_1_vec4_dot_acc(qg1_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qg1_lo, xq_lo, 0i32));
            let dot_u1 =
                q8_0_q8_1_vec4_dot_acc(qu1_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qu1_lo, xq_lo, 0i32));

            sg0 = fma(dg0 * xd, f32::cast_from(dot_g0), sg0);
            su0 = fma(du0 * xd, f32::cast_from(dot_u0), su0);
            sg1 = fma(dg1 * xd, f32::cast_from(dot_g1), sg1);
            su1 = fma(du1 * xd, f32::cast_from(dot_u1), su1);

            b += stride;
        }

        let fg0 = plane_sum(sg0);
        let fu0 = plane_sum(su0);
        let fg1 = plane_sum(sg1);
        let fu1 = plane_sum(su1);
        if UNIT_POS_PLANE == 0u32 {
            sh_act[off] = moe_act_val(fg0, fu0, situ_beta, situ_linear_beta, act_kind);
            sh_act[off + 1usize] = moe_act_val(fg1, fu1, situ_beta, situ_linear_beta, act_kind);
        }
        off += n_planes * 2usize;
    }
    sync_cube();

    if plane_pos == 0usize {
        let idx = select(lane < 8usize, lane, 0usize);
        let base4 = idx * 4usize;
        let v0 = sh_act[base4];
        let v1 = sh_act[base4 + 1usize];
        let v2 = sh_act[base4 + 2usize];
        let v3 = sh_act[base4 + 3usize];
        let mut amax = f32::max(
            f32::max(f32::abs(v0), f32::abs(v1)),
            f32::max(f32::abs(v2), f32::abs(v3)),
        );
        amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));

        if lane < 8usize {
            let out_blk = (t * k_u + slot) * blocks_ff + blk;
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            if lane == 0usize {
                act_scales[out_blk] = d;
            }
            let q0 = i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
            let q1 = i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));
            let q2 = i32::cast_from(f32::clamp(f32::round(v2 * inv_d), -127.0f32, 127.0f32));
            let q3 = i32::cast_from(f32::clamp(f32::round(v3 * inv_d), -127.0f32, 127.0f32));
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            act_qs[out_blk * 8usize + lane] = packed;
        }
    }
}

/// Fused MoE Down + weighted reduction + optional Shared Expert gated add for `d_ff == 512` (`16` blocks).
/// Grid: `(h.div_ceil(16), batch, 1)`, `CubeDim: (256, 1, 1)` -> 4 Wave64 waves/WG, 4 rows/wave, 16 lanes/row.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_down_weighted_512_q8_0_q8_1_kernel(
    down_qs: &[Vector<u32, Const<4>>],
    down_scales: &[f16],
    act_qs: &[Vector<u32, Const<4>>],
    act_scales: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    shared_gate_logit: &[f32],
    out: &mut [f32],
    h: u32,
    k_used: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] has_shared: bool,
) {
    let h_u = h as usize;
    let k_u = k_used as usize;
    let t = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let wave = PLANE_POS as usize;
    let sub_rows_per_wave = (PLANE_DIM as usize) / 16usize;
    let sub_row = lane / 16usize;
    let b_idx = lane % 16usize;
    let row = (CUBE_POS_X as usize) * 16usize + wave * sub_rows_per_wave + sub_row;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut row_acc = 0.0f32;
    if row < h_u {
        let qb_local = b_idx * 2usize;
        for slot in 0..k_u {
            let w_ex = top_w[t * k_u + slot];
            if w_ex > 0.0f32 {
                let ex = top_idx[t * k_u + slot] as usize;
                let exp_row = ex * h_u + row;
                let p = exp_row * vec4s_stride + qb_local;
                let q_lo = down_qs[p];
                let q_hi = down_qs[p + 1usize];
                let d = f32::cast_from(down_scales[exp_row * spr_f16 + b_idx]);

                let act_blk = (t * k_u + slot) * 16usize + b_idx;
                let xq_lo = act_qs[act_blk * 2usize];
                let xq_hi = act_qs[act_blk * 2usize + 1usize];
                let xd = act_scales[act_blk];
                let dot =
                    q8_0_q8_1_vec4_dot_acc(q_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q_lo, xq_lo, 0i32));
                row_acc = fma(w_ex * d * xd, f32::cast_from(dot), row_acc);
            }
        }
    }

    row_acc += plane_shuffle_xor(row_acc, 8u32);
    row_acc += plane_shuffle_xor(row_acc, 4u32);
    row_acc += plane_shuffle_xor(row_acc, 2u32);
    row_acc += plane_shuffle_xor(row_acc, 1u32);

    if row < h_u && b_idx == 0usize {
        if has_shared {
            let sg = 1.0f32 / (1.0f32 + f32::exp(-shared_gate_logit[t]));
            row_acc += shared_out[t * h_u + row] * sg;
        }
        out[t * h_u + row] = row_acc;
    }
}

/// Generic-`d_ff` MoE Down + weighted reduction + optional Shared Expert gated add (`d_ff % 32 == 0`).
/// Grid: `(h.div_ceil(4), batch, 1)`, `CubeDim: (256, 1, 1)` -> 1 Wave64 per output row.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_down_weighted_generic_q8_0_q8_1_kernel(
    down_qs: &[Vector<u32, Const<4>>],
    down_scales: &[f16],
    act_qs: &[Vector<u32, Const<4>>],
    act_scales: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    shared_gate_logit: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] has_shared: bool,
) {
    let h_u = h as usize;
    let blk_per_row = (d_ff as usize) / 32usize;
    let k_u = k_used as usize;
    let t = CUBE_POS_Y as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let row = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut row_acc = 0.0f32;
    if row < h_u {
        for slot in 0..k_u {
            let w_ex = top_w[t * k_u + slot];
            if w_ex > 0.0f32 {
                let ex = top_idx[t * k_u + slot] as usize;
                let exp_row = ex * h_u + row;
                let act_blk_base = (t * k_u + slot) * blk_per_row;
                let mut b = lane;
                while b < blk_per_row {
                    let qb = b * 2usize;
                    let p = exp_row * vec4s_stride + qb;
                    let q_lo = down_qs[p];
                    let q_hi = down_qs[p + 1usize];
                    let d = f32::cast_from(down_scales[exp_row * spr_f16 + b]);
                    let act_blk = act_blk_base + b;
                    let xq_lo = act_qs[act_blk * 2usize];
                    let xq_hi = act_qs[act_blk * 2usize + 1usize];
                    let xd = act_scales[act_blk];
                    let dot = q8_0_q8_1_vec4_dot_acc(
                        q_hi,
                        xq_hi,
                        q8_0_q8_1_vec4_dot_acc(q_lo, xq_lo, 0i32),
                    );
                    row_acc = fma(w_ex * d * xd, f32::cast_from(dot), row_acc);
                    b += PLANE_DIM as usize;
                }
            }
        }
    }

    let reduced = plane_sum(row_acc);
    if row < h_u && lane == 0usize {
        let mut total = reduced;
        if has_shared {
            let sg = 1.0f32 / (1.0f32 + f32::exp(-shared_gate_logit[t]));
            total += shared_out[t * h_u + row] * sg;
        }
        out[t * h_u + row] = total;
    }
}

/// GPU bucket-sort of `(token, slot) -> expert_id` for `batch > 16` prefill (`n_experts <= 512`).
/// Single WG (`CubeDim::new_1d(256)`), atomic-free, deterministic order:
/// writes `expert_offsets[0..=n_experts]`, `sorted_tok[total_slots]`, `sorted_w[total_slots]`,
/// and `slot_to_sorted[total_slots]` for scatter-free reduction.
#[cube(launch_unchecked)]
#[allow(clippy::needless_range_loop)]
fn moe_bucket_sort_kernel(
    top_idx: &[u32],
    top_w: &[f32],
    expert_offsets: &mut [u32],
    sorted_tok: &mut [u32],
    sorted_w: &mut [f32],
    slot_to_sorted: &mut [u32],
    total_slots: u32,
    n_experts: u32,
    k_used: u32,
) {
    let tid = UNIT_POS_X as usize;
    let n_exp = n_experts as usize;
    let total = total_slots as usize;
    let k_u = k_used as usize;

    let mut sh_counts = Shared::<[u32]>::new_slice(MAX_EXPERTS_GPU);
    let mut sh_scan = Shared::<[u32]>::new_slice(MAX_EXPERTS_GPU);
    let mut sh_idx = Shared::<[u32]>::new_slice(256usize);
    let mut sh_w = Shared::<[f32]>::new_slice(256usize);

    let mut c0 = 0u32;
    let mut c1 = 0u32;
    let e0 = tid;
    let e1 = tid + 256usize;
    let mut base = 0usize;
    while base < total {
        let rem = total - base;
        let chunk = if rem < 256usize { rem } else { 256usize };
        if tid < chunk {
            sh_idx[tid] = top_idx[base + tid];
        }
        sync_cube();
        for j in 0..chunk {
            let ex = sh_idx[j] as usize;
            if ex == e0 {
                c0 += 1u32;
            }
            if e1 < n_exp && ex == e1 {
                c1 += 1u32;
            }
        }
        sync_cube();
        base += 256usize;
    }
    if e0 < n_exp {
        sh_counts[e0] = c0;
    }
    if e1 < n_exp {
        sh_counts[e1] = c1;
    }
    sync_cube();

    if tid == 0usize {
        let mut acc = 0u32;
        for ex in 0..n_exp {
            sh_scan[ex] = acc;
            expert_offsets[ex] = acc;
            acc += sh_counts[ex];
        }
        expert_offsets[n_exp] = acc;
    }
    sync_cube();

    let mut cur0 = if e0 < n_exp {
        sh_scan[e0] as usize
    } else {
        0usize
    };
    let mut cur1 = if e1 < n_exp {
        sh_scan[e1] as usize
    } else {
        0usize
    };
    let mut base2 = 0usize;
    while base2 < total {
        let rem = total - base2;
        let chunk = if rem < 256usize { rem } else { 256usize };
        if tid < chunk {
            let slot = base2 + tid;
            sh_idx[tid] = top_idx[slot];
            sh_w[tid] = top_w[slot];
        }
        sync_cube();
        for j in 0..chunk {
            let ex = sh_idx[j] as usize;
            let slot = base2 + j;
            if ex == e0 && e0 < n_exp {
                let tok = (slot / k_u) as u32;
                sorted_tok[cur0] = tok;
                sorted_w[cur0] = sh_w[j];
                slot_to_sorted[slot] = cur0 as u32;
                cur0 += 1usize;
            }
            if e1 < n_exp && ex == e1 {
                let tok = (slot / k_u) as u32;
                sorted_tok[cur1] = tok;
                sorted_w[cur1] = sh_w[j];
                slot_to_sorted[slot] = cur1 as u32;
                cur1 += 1usize;
            }
        }
        sync_cube();
        base2 += 256usize;
    }
}

/// Gather Q8_1 activations indexed by `sorted_tok[0..total_slots]` into `grouped_x_qs` / `grouped_x_sc`.
#[cube(launch_unchecked)]
fn moe_gather_q8_1_kernel(
    x_qs: &[u32],
    x_scales: &[f32],
    sorted_tok: &[u32],
    grouped_x_qs: &mut [u32],
    grouped_x_scales: &mut [f32],
    blocks_per_row: u32,
) {
    let slot_pos = CUBE_POS_X as usize;
    let bpr = blocks_per_row as usize;
    let tok = sorted_tok[slot_pos] as usize;
    let tid = UNIT_POS_X as usize;
    let qs_words = bpr * 8usize;

    let src_q = tok * qs_words;
    let dst_q = slot_pos * qs_words;
    let mut w = tid;
    while w < qs_words {
        grouped_x_qs[dst_q + w] = x_qs[src_q + w];
        w += CUBE_DIM_X as usize;
    }

    let src_s = tok * bpr;
    let dst_s = slot_pos * bpr;
    let mut b = tid;
    while b < bpr {
        grouped_x_scales[dst_s + b] = x_scales[src_s + b];
        b += CUBE_DIM_X as usize;
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn moe_accum_gu_group4(
    grouped_x_qs: &[Vector<u32, Const<4>>],
    grouped_x_scales: &[f32],
    qg_lo: Vector<u32, Const<4>>,
    qg_hi: Vector<u32, Const<4>>,
    dg: f32,
    qu_lo: Vector<u32, Const<4>>,
    qu_hi: Vector<u32, Const<4>>,
    du: f32,
    m_start: usize,
    rem_cnt: usize,
    blocks_per_row: usize,
    b: usize,
    acc_g: &mut Vector<f32, Const<4>>,
    acc_u: &mut Vector<f32, Const<4>>,
) {
    let qb = b * 2usize;
    #[unroll]
    for m in 0usize..4usize {
        if m < rem_cnt {
            let slot = m_start + m;
            let xv_base = slot * blocks_per_row * 2usize + qb;
            let xq_lo = grouped_x_qs[xv_base];
            let xq_hi = grouped_x_qs[xv_base + 1usize];
            let xd = grouped_x_scales[slot * blocks_per_row + b];
            let dot_g =
                q8_0_q8_1_vec4_dot_acc(qg_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qg_lo, xq_lo, 0i32));
            let dot_u =
                q8_0_q8_1_vec4_dot_acc(qu_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qu_lo, xq_lo, 0i32));
            acc_g.insert(m, fma(dg * xd, f32::cast_from(dot_g), acc_g.extract(m)));
            acc_u.insert(m, fma(du * xd, f32::cast_from(dot_u), acc_u.extract(m)));
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn moe_reduce_store_gu_group4(
    acc_g: Vector<f32, Const<4>>,
    acc_u: Vector<f32, Const<4>>,
    sh_act: &mut Shared<[f32]>,
    m_off: usize,
    cnt: usize,
    off: usize,
    situ_beta: f32,
    situ_linear_beta: f32,
    #[comptime] act_kind: u32,
) {
    #[unroll]
    for m in 0usize..4usize {
        let gm = m_off + m;
        if gm < cnt {
            let fg = plane_sum(acc_g.extract(m));
            let fu = plane_sum(acc_u.extract(m));
            if UNIT_POS_PLANE == 0u32 {
                sh_act[gm * 32usize + off] =
                    moe_act_val(fg, fu, situ_beta, situ_linear_beta, act_kind);
            }
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn moe_accum_down_group4(
    grouped_act_qs: &[Vector<u32, Const<4>>],
    grouped_act_scales: &[f32],
    q_lo: Vector<u32, Const<4>>,
    q_hi: Vector<u32, Const<4>>,
    d: f32,
    m_start: usize,
    rem_cnt: usize,
    blk_per_row: usize,
    b: usize,
    acc: Vector<f32, Const<4>>,
) -> Vector<f32, Const<4>> {
    let mut out = acc;
    #[unroll]
    for m in 0usize..4usize {
        if m < rem_cnt {
            let act_blk = (m_start + m) * blk_per_row + b;
            let xq_lo = grouped_act_qs[act_blk * 2usize];
            let xq_hi = grouped_act_qs[act_blk * 2usize + 1usize];
            let xd = grouped_act_scales[act_blk];
            let dot =
                q8_0_q8_1_vec4_dot_acc(q_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q_lo, xq_lo, 0i32));
            out.insert(m, fma(d * xd, f32::cast_from(dot), out.extract(m)));
        }
    }
    out
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn moe_reduce_store_down_group4(
    acc: Vector<f32, Const<4>>,
    sorted_w: &[f32],
    grouped_out: &mut [f32],
    m_base: usize,
    m_off: usize,
    cnt: usize,
    row: usize,
    h_u: usize,
    b_idx: usize,
) {
    #[unroll]
    for m in 0usize..4usize {
        let gm = m_off + m;
        if gm < cnt {
            let mut s = acc.extract(m);
            s += plane_shuffle_xor(s, 8u32);
            s += plane_shuffle_xor(s, 4u32);
            s += plane_shuffle_xor(s, 2u32);
            s += plane_shuffle_xor(s, 1u32);
            if row < h_u && b_idx == 0usize {
                let p_slot = m_base + gm;
                grouped_out[p_slot * h_u + row] = s * sorted_w[p_slot];
            }
        }
    }
}

/// Grouped MoE Gate + Up + SwiGLU `Q8_0 x Q8_1` (`BM = 16` sorted tokens reused per weight load).
/// Grid: `(d_ff / 32, n_experts, 1)`, `CubeDim: (256, 1, 1)`. Skips empty experts immediately.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_grouped_gate_up_swiglu_q8_0_q8_1_kernel(
    gate_qs: &[Vector<u32, Const<4>>],
    gate_scales: &[f16],
    up_qs: &[Vector<u32, Const<4>>],
    up_scales: &[f16],
    grouped_x_qs: &[Vector<u32, Const<4>>],
    grouped_x_scales: &[f32],
    expert_offsets: &[u32],
    grouped_act_qs: &mut [u32],
    grouped_act_scales: &mut [f32],
    d_ff: u32,
    h: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    situ_beta: f32,
    situ_linear_beta: f32,
    #[comptime] act_kind: u32,
) {
    let blk = CUBE_POS_X as usize;
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }

    let d_ff_u = d_ff as usize;
    let h_u = h as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let plane_pos = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let blocks_per_row = h_u / 32usize;
    let blocks_ff = d_ff_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let exp_row_base = ex * d_ff_u + blk * 32usize;

    let mut sh_act = Shared::<[f32]>::new_slice(16usize * 32usize);

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 16usize { 16usize } else { rem };

        let mut off = plane_pos;
        while off < 32usize {
            let r = exp_row_base + off;

            let mut ag0 = Vector::<f32, Const<4>>::new(0.0f32);
            let mut au0 = Vector::<f32, Const<4>>::new(0.0f32);
            let mut ag1 = Vector::<f32, Const<4>>::new(0.0f32);
            let mut au1 = Vector::<f32, Const<4>>::new(0.0f32);
            let mut ag2 = Vector::<f32, Const<4>>::new(0.0f32);
            let mut au2 = Vector::<f32, Const<4>>::new(0.0f32);
            let mut ag3 = Vector::<f32, Const<4>>::new(0.0f32);
            let mut au3 = Vector::<f32, Const<4>>::new(0.0f32);

            let mut b = lane;
            while b < blocks_per_row {
                let p = r * vec4s_stride + b * 2usize;
                let qg_lo = gate_qs[p];
                let qg_hi = gate_qs[p + 1usize];
                let dg = f32::cast_from(gate_scales[r * spr_f16 + b]);
                let qu_lo = up_qs[p];
                let qu_hi = up_qs[p + 1usize];
                let du = f32::cast_from(up_scales[r * spr_f16 + b]);

                moe_accum_gu_group4(
                    grouped_x_qs,
                    grouped_x_scales,
                    qg_lo,
                    qg_hi,
                    dg,
                    qu_lo,
                    qu_hi,
                    du,
                    m_base,
                    cnt,
                    blocks_per_row,
                    b,
                    &mut ag0,
                    &mut au0,
                );
                if cnt > 4usize {
                    moe_accum_gu_group4(
                        grouped_x_qs,
                        grouped_x_scales,
                        qg_lo,
                        qg_hi,
                        dg,
                        qu_lo,
                        qu_hi,
                        du,
                        m_base + 4usize,
                        cnt - 4usize,
                        blocks_per_row,
                        b,
                        &mut ag1,
                        &mut au1,
                    );
                }
                if cnt > 8usize {
                    moe_accum_gu_group4(
                        grouped_x_qs,
                        grouped_x_scales,
                        qg_lo,
                        qg_hi,
                        dg,
                        qu_lo,
                        qu_hi,
                        du,
                        m_base + 8usize,
                        cnt - 8usize,
                        blocks_per_row,
                        b,
                        &mut ag2,
                        &mut au2,
                    );
                }
                if cnt > 12usize {
                    moe_accum_gu_group4(
                        grouped_x_qs,
                        grouped_x_scales,
                        qg_lo,
                        qg_hi,
                        dg,
                        qu_lo,
                        qu_hi,
                        du,
                        m_base + 12usize,
                        cnt - 12usize,
                        blocks_per_row,
                        b,
                        &mut ag3,
                        &mut au3,
                    );
                }
                b += stride;
            }

            moe_reduce_store_gu_group4(
                ag0,
                au0,
                &mut sh_act,
                0usize,
                cnt,
                off,
                situ_beta,
                situ_linear_beta,
                act_kind,
            );
            if cnt > 4usize {
                moe_reduce_store_gu_group4(
                    ag1,
                    au1,
                    &mut sh_act,
                    4usize,
                    cnt,
                    off,
                    situ_beta,
                    situ_linear_beta,
                    act_kind,
                );
            }
            if cnt > 8usize {
                moe_reduce_store_gu_group4(
                    ag2,
                    au2,
                    &mut sh_act,
                    8usize,
                    cnt,
                    off,
                    situ_beta,
                    situ_linear_beta,
                    act_kind,
                );
            }
            if cnt > 12usize {
                moe_reduce_store_gu_group4(
                    ag3,
                    au3,
                    &mut sh_act,
                    12usize,
                    cnt,
                    off,
                    situ_beta,
                    situ_linear_beta,
                    act_kind,
                );
            }
            off += n_planes;
        }
        sync_cube();

        let mut m = plane_pos;
        while m < cnt {
            let idx = select(lane < 8usize, lane, 0usize);
            let base4 = m * 32usize + idx * 4usize;
            let v0 = sh_act[base4];
            let v1 = sh_act[base4 + 1usize];
            let v2 = sh_act[base4 + 2usize];
            let v3 = sh_act[base4 + 3usize];
            let mut amax = f32::max(
                f32::max(f32::abs(v0), f32::abs(v1)),
                f32::max(f32::abs(v2), f32::abs(v3)),
            );
            amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));

            if lane < 8usize {
                let out_blk = (m_base + m) * blocks_ff + blk;
                let d = amax / 127.0f32;
                let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
                if lane == 0usize {
                    grouped_act_scales[out_blk] = d;
                }
                let q0 = i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
                let q1 = i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));
                let q2 = i32::cast_from(f32::clamp(f32::round(v2 * inv_d), -127.0f32, 127.0f32));
                let q3 = i32::cast_from(f32::clamp(f32::round(v3 * inv_d), -127.0f32, 127.0f32));
                let packed = (u32::reinterpret(q0) & 0xFFu32)
                    | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                    | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                    | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
                grouped_act_qs[out_blk * 8usize + lane] = packed;
            }
            m += n_planes;
        }
        sync_cube();
        m_base += 16usize;
    }
}

/// Grouped MoE Down projection + weight multiply (`BM = 16` sorted tokens reused per weight load).
/// Grid: `(h.div_ceil(16), n_experts, 1)`, `CubeDim: (256, 1, 1)` (4 waves * 4 rows for `d_ff == 512`, or 1 row/wave fallback).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_grouped_down_q8_0_q8_1_kernel(
    down_qs: &[Vector<u32, Const<4>>],
    down_scales: &[f16],
    grouped_act_qs: &[Vector<u32, Const<4>>],
    grouped_act_scales: &[f32],
    expert_offsets: &[u32],
    sorted_w: &[f32],
    grouped_out: &mut [f32],
    h: u32,
    d_ff: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
) {
    let tile_y = CUBE_POS_X as usize;
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }

    let h_u = h as usize;
    let blk_per_row = (d_ff as usize) / 32usize;
    let lane = UNIT_POS_PLANE as usize;
    let wave = PLANE_POS as usize;
    let sub_row = lane / 16usize;
    let b_idx = lane % 16usize;
    let rows_per_wave = (PLANE_DIM as usize) / 16usize;
    let row = tile_y * 16usize + wave * rows_per_wave + sub_row;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 16usize { 16usize } else { rem };

        let mut acc0 = Vector::<f32, Const<4>>::new(0.0f32);
        let mut acc1 = Vector::<f32, Const<4>>::new(0.0f32);
        let mut acc2 = Vector::<f32, Const<4>>::new(0.0f32);
        let mut acc3 = Vector::<f32, Const<4>>::new(0.0f32);
        if row < h_u {
            let exp_row = ex * h_u + row;
            let mut b = b_idx;
            while b < blk_per_row {
                let p = exp_row * vec4s_stride + b * 2usize;
                let q_lo = down_qs[p];
                let q_hi = down_qs[p + 1usize];
                let d = f32::cast_from(down_scales[exp_row * spr_f16 + b]);

                acc0 = moe_accum_down_group4(
                    grouped_act_qs,
                    grouped_act_scales,
                    q_lo,
                    q_hi,
                    d,
                    m_base,
                    cnt,
                    blk_per_row,
                    b,
                    acc0,
                );
                if cnt > 4usize {
                    acc1 = moe_accum_down_group4(
                        grouped_act_qs,
                        grouped_act_scales,
                        q_lo,
                        q_hi,
                        d,
                        m_base + 4usize,
                        cnt - 4usize,
                        blk_per_row,
                        b,
                        acc1,
                    );
                }
                if cnt > 8usize {
                    acc2 = moe_accum_down_group4(
                        grouped_act_qs,
                        grouped_act_scales,
                        q_lo,
                        q_hi,
                        d,
                        m_base + 8usize,
                        cnt - 8usize,
                        blk_per_row,
                        b,
                        acc2,
                    );
                }
                if cnt > 12usize {
                    acc3 = moe_accum_down_group4(
                        grouped_act_qs,
                        grouped_act_scales,
                        q_lo,
                        q_hi,
                        d,
                        m_base + 12usize,
                        cnt - 12usize,
                        blk_per_row,
                        b,
                        acc3,
                    );
                }
                b += 16usize;
            }
        }

        moe_reduce_store_down_group4(
            acc0,
            sorted_w,
            grouped_out,
            m_base,
            0usize,
            cnt,
            row,
            h_u,
            b_idx,
        );
        if cnt > 4usize {
            moe_reduce_store_down_group4(
                acc1,
                sorted_w,
                grouped_out,
                m_base,
                4usize,
                cnt,
                row,
                h_u,
                b_idx,
            );
        }
        if cnt > 8usize {
            moe_reduce_store_down_group4(
                acc2,
                sorted_w,
                grouped_out,
                m_base,
                8usize,
                cnt,
                row,
                h_u,
                b_idx,
            );
        }
        if cnt > 12usize {
            moe_reduce_store_down_group4(
                acc3,
                sorted_w,
                grouped_out,
                m_base,
                12usize,
                cnt,
                row,
                h_u,
                b_idx,
            );
        }
        m_base += 16usize;
    }
}

/// Single-pass Wave64 Grouped MoE Gate + Up + SwiGLU for `h == 2048` (`blocks_per_row == 64 == PLANE_DIM`).
/// Hoists Gate/Up weights once per `BM = 64` token chunk (eliminating 2x weight DRAM re-reads and skipping `moe_gather_q8_1`).
/// Grid: `(d_ff / 32, n_experts, 1)`, `CubeDim: (256, 1, 1)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_grouped_gate_up_swiglu_h2048_w64_kernel(
    gate_qs: &[Vector<u32, Const<4>>],
    gate_scales: &[f16],
    up_qs: &[Vector<u32, Const<4>>],
    up_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    sorted_tok: &[u32],
    expert_offsets: &[u32],
    grouped_act_qs: &mut [u32],
    grouped_act_scales: &mut [f32],
    d_ff: u32,
    h: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    situ_beta: f32,
    situ_linear_beta: f32,
    #[comptime] act_kind: u32,
) {
    let blk = CUBE_POS_X as usize;
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let plane_pos = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let d_ff_u = d_ff as usize;
    let blocks_ff = d_ff_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let exp_row_base = ex * d_ff_u + blk * 32usize;
    let h_blocks = (h as usize) / 32usize;

    let mut sh_act = Shared::<[f32]>::new_slice(64usize * 32usize);
    let mut sh_tok = Shared::<[u32]>::new_slice(64usize);

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 64usize { 64usize } else { rem };

        if tid < cnt {
            sh_tok[tid] = sorted_tok[m_base + tid];
        }
        sync_cube();

        for iter in 0..4usize {
            let off0 = iter * 8usize + plane_pos * 2usize;
            let off1 = off0 + 1usize;
            let r0 = exp_row_base + off0;
            let r1 = exp_row_base + off1;

            let p0 = r0 * vec4s_stride + lane * 2usize;
            let qg0_lo = gate_qs[p0];
            let qg0_hi = gate_qs[p0 + 1usize];
            let dg0 = f32::cast_from(gate_scales[r0 * spr_f16 + lane]);
            let qu0_lo = up_qs[p0];
            let qu0_hi = up_qs[p0 + 1usize];
            let du0 = f32::cast_from(up_scales[r0 * spr_f16 + lane]);

            let p1 = r1 * vec4s_stride + lane * 2usize;
            let qg1_lo = gate_qs[p1];
            let qg1_hi = gate_qs[p1 + 1usize];
            let dg1 = f32::cast_from(gate_scales[r1 * spr_f16 + lane]);
            let qu1_lo = up_qs[p1];
            let qu1_hi = up_qs[p1 + 1usize];
            let du1 = f32::cast_from(up_scales[r1 * spr_f16 + lane]);

            for m in 0..cnt {
                let tok = sh_tok[m] as usize;
                let x_blk = tok * h_blocks + lane;
                let xq_lo = x_qs[x_blk * 2usize];
                let xq_hi = x_qs[x_blk * 2usize + 1usize];
                let xd = x_scales[x_blk];

                let d_g0 = q8_0_q8_1_vec4_dot_acc(
                    qg0_hi,
                    xq_hi,
                    q8_0_q8_1_vec4_dot_acc(qg0_lo, xq_lo, 0i32),
                );
                let d_u0 = q8_0_q8_1_vec4_dot_acc(
                    qu0_hi,
                    xq_hi,
                    q8_0_q8_1_vec4_dot_acc(qu0_lo, xq_lo, 0i32),
                );
                let d_g1 = q8_0_q8_1_vec4_dot_acc(
                    qg1_hi,
                    xq_hi,
                    q8_0_q8_1_vec4_dot_acc(qg1_lo, xq_lo, 0i32),
                );
                let d_u1 = q8_0_q8_1_vec4_dot_acc(
                    qu1_hi,
                    xq_hi,
                    q8_0_q8_1_vec4_dot_acc(qu1_lo, xq_lo, 0i32),
                );

                let tg0 = plane_sum(dg0 * xd * f32::cast_from(d_g0));
                let tu0 = plane_sum(du0 * xd * f32::cast_from(d_u0));
                let tg1 = plane_sum(dg1 * xd * f32::cast_from(d_g1));
                let tu1 = plane_sum(du1 * xd * f32::cast_from(d_u1));

                if lane == 0usize {
                    sh_act[m * 32usize + off0] =
                        moe_act_val(tg0, tu0, situ_beta, situ_linear_beta, act_kind);
                    sh_act[m * 32usize + off1] =
                        moe_act_val(tg1, tu1, situ_beta, situ_linear_beta, act_kind);
                }
            }
        }
        sync_cube();

        let mut m = plane_pos;
        while m < cnt {
            let idx = select(lane < 8usize, lane, 0usize);
            let base4 = m * 32usize + idx * 4usize;
            let v0 = sh_act[base4];
            let v1 = sh_act[base4 + 1usize];
            let v2 = sh_act[base4 + 2usize];
            let v3 = sh_act[base4 + 3usize];
            let mut amax = f32::max(
                f32::max(f32::abs(v0), f32::abs(v1)),
                f32::max(f32::abs(v2), f32::abs(v3)),
            );
            amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));

            if lane < 8usize {
                let out_blk = (m_base + m) * blocks_ff + blk;
                let d = amax / 127.0f32;
                let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
                if lane == 0usize {
                    grouped_act_scales[out_blk] = d;
                }
                let q0 = i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
                let q1 = i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));
                let q2 = i32::cast_from(f32::clamp(f32::round(v2 * inv_d), -127.0f32, 127.0f32));
                let q3 = i32::cast_from(f32::clamp(f32::round(v3 * inv_d), -127.0f32, 127.0f32));
                let packed = (u32::reinterpret(q0) & 0xFFu32)
                    | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                    | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                    | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
                grouped_act_qs[out_blk * 8usize + lane] = packed;
            }
            m += 4usize;
        }
        sync_cube();
        m_base += 64usize;
    }
}

/// Single-pass Wave32 Grouped MoE Gate + Up + SwiGLU for `h == 2048` (`64` Q8 blocks = `2 * PLANE_DIM`).
/// Each of 32 lanes reads 2 blocks (`lane * 2`, `lane * 2 + 1`), hoisting 2 output rows per wave per iter
/// (`8` waves * `2` rows * `2` iters = `32` rows/WG), streaming up to 64 tokens per pass directly from `x_qs`.
/// Grid: `(d_ff / 32, n_experts, 1)`, `CubeDim: (256, 1, 1)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_grouped_gate_up_swiglu_h2048_w32_kernel(
    gate_qs: &[Vector<u32, Const<4>>],
    gate_scales: &[f16],
    up_qs: &[Vector<u32, Const<4>>],
    up_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    sorted_tok: &[u32],
    expert_offsets: &[u32],
    grouped_act_qs: &mut [u32],
    grouped_act_scales: &mut [f32],
    d_ff: u32,
    h: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    situ_beta: f32,
    situ_linear_beta: f32,
    #[comptime] act_kind: u32,
) {
    let blk = CUBE_POS_X as usize;
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let plane_pos = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let d_ff_u = d_ff as usize;
    let blocks_ff = d_ff_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let exp_row_base = ex * d_ff_u + blk * 32usize;
    let h_blocks = (h as usize) / 32usize;
    let b0 = lane * 2usize;
    let b1 = b0 + 1usize;

    let mut sh_act = Shared::<[f32]>::new_slice(64usize * 32usize);
    let mut sh_tok = Shared::<[u32]>::new_slice(64usize);

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 64usize { 64usize } else { rem };

        if tid < cnt {
            sh_tok[tid] = sorted_tok[m_base + tid];
        }
        sync_cube();

        for iter in 0..2usize {
            let off0 = iter * 16usize + plane_pos * 2usize;
            let off1 = off0 + 1usize;
            let r0 = exp_row_base + off0;
            let r1 = exp_row_base + off1;

            let p0 = r0 * vec4s_stride + b0 * 2usize;
            let qg0_0_lo = gate_qs[p0];
            let qg0_0_hi = gate_qs[p0 + 1usize];
            let qg0_1_lo = gate_qs[p0 + 2usize];
            let qg0_1_hi = gate_qs[p0 + 3usize];
            let dg0_0 = f32::cast_from(gate_scales[r0 * spr_f16 + b0]);
            let dg0_1 = f32::cast_from(gate_scales[r0 * spr_f16 + b1]);

            let qu0_0_lo = up_qs[p0];
            let qu0_0_hi = up_qs[p0 + 1usize];
            let qu0_1_lo = up_qs[p0 + 2usize];
            let qu0_1_hi = up_qs[p0 + 3usize];
            let du0_0 = f32::cast_from(up_scales[r0 * spr_f16 + b0]);
            let du0_1 = f32::cast_from(up_scales[r0 * spr_f16 + b1]);

            let p1 = r1 * vec4s_stride + b0 * 2usize;
            let qg1_0_lo = gate_qs[p1];
            let qg1_0_hi = gate_qs[p1 + 1usize];
            let qg1_1_lo = gate_qs[p1 + 2usize];
            let qg1_1_hi = gate_qs[p1 + 3usize];
            let dg1_0 = f32::cast_from(gate_scales[r1 * spr_f16 + b0]);
            let dg1_1 = f32::cast_from(gate_scales[r1 * spr_f16 + b1]);

            let qu1_0_lo = up_qs[p1];
            let qu1_0_hi = up_qs[p1 + 1usize];
            let qu1_1_lo = up_qs[p1 + 2usize];
            let qu1_1_hi = up_qs[p1 + 3usize];
            let du1_0 = f32::cast_from(up_scales[r1 * spr_f16 + b0]);
            let du1_1 = f32::cast_from(up_scales[r1 * spr_f16 + b1]);

            for m in 0..cnt {
                let tok = sh_tok[m] as usize;
                let x_blk0 = tok * h_blocks + b0;
                let x_blk1 = x_blk0 + 1usize;
                let xq0_lo = x_qs[x_blk0 * 2usize];
                let xq0_hi = x_qs[x_blk0 * 2usize + 1usize];
                let xd0 = x_scales[x_blk0];
                let xq1_lo = x_qs[x_blk1 * 2usize];
                let xq1_hi = x_qs[x_blk1 * 2usize + 1usize];
                let xd1 = x_scales[x_blk1];

                let dg0_d0 = q8_0_q8_1_vec4_dot_acc(
                    qg0_0_hi,
                    xq0_hi,
                    q8_0_q8_1_vec4_dot_acc(qg0_0_lo, xq0_lo, 0i32),
                );
                let dg0_d1 = q8_0_q8_1_vec4_dot_acc(
                    qg0_1_hi,
                    xq1_hi,
                    q8_0_q8_1_vec4_dot_acc(qg0_1_lo, xq1_lo, 0i32),
                );
                let du0_d0 = q8_0_q8_1_vec4_dot_acc(
                    qu0_0_hi,
                    xq0_hi,
                    q8_0_q8_1_vec4_dot_acc(qu0_0_lo, xq0_lo, 0i32),
                );
                let du0_d1 = q8_0_q8_1_vec4_dot_acc(
                    qu0_1_hi,
                    xq1_hi,
                    q8_0_q8_1_vec4_dot_acc(qu0_1_lo, xq1_lo, 0i32),
                );

                let dg1_d0 = q8_0_q8_1_vec4_dot_acc(
                    qg1_0_hi,
                    xq0_hi,
                    q8_0_q8_1_vec4_dot_acc(qg1_0_lo, xq0_lo, 0i32),
                );
                let dg1_d1 = q8_0_q8_1_vec4_dot_acc(
                    qg1_1_hi,
                    xq1_hi,
                    q8_0_q8_1_vec4_dot_acc(qg1_1_lo, xq1_lo, 0i32),
                );
                let du1_d0 = q8_0_q8_1_vec4_dot_acc(
                    qu1_0_hi,
                    xq0_hi,
                    q8_0_q8_1_vec4_dot_acc(qu1_0_lo, xq0_lo, 0i32),
                );
                let du1_d1 = q8_0_q8_1_vec4_dot_acc(
                    qu1_1_hi,
                    xq1_hi,
                    q8_0_q8_1_vec4_dot_acc(qu1_1_lo, xq1_lo, 0i32),
                );

                let tg0 = plane_sum(fma(
                    dg0_0 * xd0,
                    f32::cast_from(dg0_d0),
                    dg0_1 * xd1 * f32::cast_from(dg0_d1),
                ));
                let tu0 = plane_sum(fma(
                    du0_0 * xd0,
                    f32::cast_from(du0_d0),
                    du0_1 * xd1 * f32::cast_from(du0_d1),
                ));
                let tg1 = plane_sum(fma(
                    dg1_0 * xd0,
                    f32::cast_from(dg1_d0),
                    dg1_1 * xd1 * f32::cast_from(dg1_d1),
                ));
                let tu1 = plane_sum(fma(
                    du1_0 * xd0,
                    f32::cast_from(du1_d0),
                    du1_1 * xd1 * f32::cast_from(du1_d1),
                ));

                if lane == 0usize {
                    sh_act[m * 32usize + off0] =
                        moe_act_val(tg0, tu0, situ_beta, situ_linear_beta, act_kind);
                    sh_act[m * 32usize + off1] =
                        moe_act_val(tg1, tu1, situ_beta, situ_linear_beta, act_kind);
                }
            }
        }
        sync_cube();

        let mut m = plane_pos;
        while m < cnt {
            let idx = select(lane < 8usize, lane, 0usize);
            let base4 = m * 32usize + idx * 4usize;
            let v0 = sh_act[base4];
            let v1 = sh_act[base4 + 1usize];
            let v2 = sh_act[base4 + 2usize];
            let v3 = sh_act[base4 + 3usize];
            let mut amax = f32::max(
                f32::max(f32::abs(v0), f32::abs(v1)),
                f32::max(f32::abs(v2), f32::abs(v3)),
            );
            amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));

            if lane < 8usize {
                let out_blk = (m_base + m) * blocks_ff + blk;
                let d = amax / 127.0f32;
                let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
                if lane == 0usize {
                    grouped_act_scales[out_blk] = d;
                }
                let q0 = i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
                let q1 = i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));
                let q2 = i32::cast_from(f32::clamp(f32::round(v2 * inv_d), -127.0f32, 127.0f32));
                let q3 = i32::cast_from(f32::clamp(f32::round(v3 * inv_d), -127.0f32, 127.0f32));
                let packed = (u32::reinterpret(q0) & 0xFFu32)
                    | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                    | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                    | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
                grouped_act_qs[out_blk * 8usize + lane] = packed;
            }
            m += 8usize;
        }
        sync_cube();
        m_base += 64usize;
    }
}

/// Single-pass Wave64/Wave32 Grouped MoE Down projection for `d_ff == 512` (`16` Q8 blocks).
/// Hoists all 4 weight rows once before streaming through `start..end` (`4` output rows/thread, `64` rows/WG).
/// Grid: `(h / 64, n_experts, 1)`, `CubeDim: (256, 1, 1)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_grouped_down_d512_w64_kernel(
    down_qs: &[Vector<u32, Const<4>>],
    down_scales: &[f16],
    grouped_act_qs: &[Vector<u32, Const<4>>],
    grouped_act_scales: &[f32],
    expert_offsets: &[u32],
    sorted_w: &[f32],
    grouped_out: &mut [f32],
    h: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
) {
    let tile_y = CUBE_POS_X as usize;
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }

    let h_u = h as usize;
    let lane = UNIT_POS_PLANE as usize;
    let wave = PLANE_POS as usize;
    let sub_rows_per_wave = (PLANE_DIM as usize) / 16usize;
    let sub_row = lane / 16usize;
    let b_idx = lane % 16usize;
    let base_row = tile_y * 64usize + wave * (sub_rows_per_wave * 4usize) + sub_row * 4usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let er0 = ex * h_u + base_row;
    let er1 = er0 + 1usize;
    let er2 = er0 + 2usize;
    let er3 = er0 + 3usize;

    let p0 = er0 * vec4s_stride + b_idx * 2usize;
    let q0_lo = down_qs[p0];
    let q0_hi = down_qs[p0 + 1usize];
    let d0 = f32::cast_from(down_scales[er0 * spr_f16 + b_idx]);

    let p1 = er1 * vec4s_stride + b_idx * 2usize;
    let q1_lo = down_qs[p1];
    let q1_hi = down_qs[p1 + 1usize];
    let d1 = f32::cast_from(down_scales[er1 * spr_f16 + b_idx]);

    let p2 = er2 * vec4s_stride + b_idx * 2usize;
    let q2_lo = down_qs[p2];
    let q2_hi = down_qs[p2 + 1usize];
    let d2 = f32::cast_from(down_scales[er2 * spr_f16 + b_idx]);

    let p3 = er3 * vec4s_stride + b_idx * 2usize;
    let q3_lo = down_qs[p3];
    let q3_hi = down_qs[p3 + 1usize];
    let d3 = f32::cast_from(down_scales[er3 * spr_f16 + b_idx]);

    let mut m = start;
    while m < end {
        let act_blk = m * 16usize + b_idx;
        let xq_lo = grouped_act_qs[act_blk * 2usize];
        let xq_hi = grouped_act_qs[act_blk * 2usize + 1usize];
        let xd = grouped_act_scales[act_blk];
        let sw = sorted_w[m];

        let mut s0 = d0
            * xd
            * f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                q0_hi,
                xq_hi,
                q8_0_q8_1_vec4_dot_acc(q0_lo, xq_lo, 0i32),
            ));
        let mut s1 = d1
            * xd
            * f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                q1_hi,
                xq_hi,
                q8_0_q8_1_vec4_dot_acc(q1_lo, xq_lo, 0i32),
            ));
        let mut s2 = d2
            * xd
            * f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                q2_hi,
                xq_hi,
                q8_0_q8_1_vec4_dot_acc(q2_lo, xq_lo, 0i32),
            ));
        let mut s3 = d3
            * xd
            * f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                q3_hi,
                xq_hi,
                q8_0_q8_1_vec4_dot_acc(q3_lo, xq_lo, 0i32),
            ));

        s0 += plane_shuffle_xor(s0, 8u32);
        s0 += plane_shuffle_xor(s0, 4u32);
        s0 += plane_shuffle_xor(s0, 2u32);
        s0 += plane_shuffle_xor(s0, 1u32);

        s1 += plane_shuffle_xor(s1, 8u32);
        s1 += plane_shuffle_xor(s1, 4u32);
        s1 += plane_shuffle_xor(s1, 2u32);
        s1 += plane_shuffle_xor(s1, 1u32);

        s2 += plane_shuffle_xor(s2, 8u32);
        s2 += plane_shuffle_xor(s2, 4u32);
        s2 += plane_shuffle_xor(s2, 2u32);
        s2 += plane_shuffle_xor(s2, 1u32);

        s3 += plane_shuffle_xor(s3, 8u32);
        s3 += plane_shuffle_xor(s3, 4u32);
        s3 += plane_shuffle_xor(s3, 2u32);
        s3 += plane_shuffle_xor(s3, 1u32);

        if b_idx == 0usize {
            let out_base = m * h_u + base_row;
            grouped_out[out_base] = s0 * sw;
            grouped_out[out_base + 1usize] = s1 * sw;
            grouped_out[out_base + 2usize] = s2 * sw;
            grouped_out[out_base + 3usize] = s3 * sw;
        }
        m += 1usize;
    }
}

/// Wave32 FP16 WMMA (`16x16x16`, `BK=64`) Grouped MoE Gate + Up + SwiGLU emitting `Q8_1` activations (`h % 64 == 0`, ~17.3 KiB LDS).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_grouped_gate_up_swiglu_wmma_bk64_f16_w32_kernel(
    gate_qs: &[Vector<u32, Const<4>>],
    gate_scales: &[f16],
    up_qs: &[Vector<u32, Const<4>>],
    up_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    sorted_tok: &[u32],
    expert_offsets: &[u32],
    grouped_act_qs: &mut [u32],
    grouped_act_scales: &mut [f32],
    d_ff: u32,
    h: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    situ_beta: f32,
    situ_linear_beta: f32,
    #[comptime] act_kind: u32,
) {
    let blk = CUBE_POS_X as usize;
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let d_ff_u = d_ff as usize;
    let h_u = h as usize;
    let blocks_h = h_u / 32usize;
    let k_tiles = h_u / 64usize;
    let blocks_ff = d_ff_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let exp_row_base = ex * d_ff_u + blk * 32usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 72usize);
    let mut sh_g = Shared::<[f16]>::new_slice(32usize * 72usize);
    let mut sh_u = Shared::<[f16]>::new_slice(32usize * 72usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);
    let mut sh_act = Shared::<[f32]>::new_slice(16usize * 32usize);
    let mut sh_tok = Shared::<[u32]>::new_slice(16usize);

    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 16usize { 16usize } else { rem };
        if tid < cnt {
            sh_tok[tid] = sorted_tok[m_base + tid];
        }
        sync_cube();

        let c_mat = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );

        let is_up = tid >= 64usize;
        let w_loc = tid % 64usize;
        let wr = w_loc / 2usize;
        let wkv = w_loc % 2usize;
        let gr = exp_row_base + wr;

        for kt in 0..k_tiles {
            #[unroll]
            for sub in 0..2usize {
                let bk = kt * 2usize + sub;
                if tid < 32usize {
                    let xm = tid / 2usize;
                    let xkv = tid % 2usize;
                    let sh_off = xm * 72usize + sub * 32usize + xkv * 16usize;
                    if xm < cnt {
                        let tok = sh_tok[xm] as usize;
                        let xd = x_scales[tok * blocks_h + bk];
                        let xq = x_qs[(tok * blocks_h + bk) * 2usize + xkv];
                        #[unroll]
                        for wi in 0..4usize {
                            let qw = xq.extract(wi);
                            #[unroll]
                            for c in 0..4usize {
                                let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                                sh_x[sh_off + wi * 4usize + c] = f16::cast_from(q_f * xd);
                            }
                        }
                    } else {
                        let z = f16::new(0.0f32);
                        #[unroll]
                        for c in 0..16usize {
                            sh_x[sh_off + c] = z;
                        }
                    }
                }

                let w_sh_off = wr * 72usize + sub * 32usize + wkv * 16usize;
                if is_up {
                    let wq = up_qs[gr * vec4s_stride + bk * 2usize + wkv];
                    let wd = f32::cast_from(up_scales[gr * spr_f16 + bk]);
                    #[unroll]
                    for wi in 0..4usize {
                        let qw = wq.extract(wi);
                        #[unroll]
                        for c in 0..4usize {
                            let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                            sh_u[w_sh_off + wi * 4usize + c] = f16::cast_from(q_f * wd);
                        }
                    }
                } else {
                    let wq = gate_qs[gr * vec4s_stride + bk * 2usize + wkv];
                    let wd = f32::cast_from(gate_scales[gr * spr_f16 + bk]);
                    #[unroll]
                    for wi in 0..4usize {
                        let qw = wq.extract(wi);
                        #[unroll]
                        for c in 0..4usize {
                            let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                            sh_g[w_sh_off + wi * 4usize + c] = f16::cast_from(q_f * wd);
                        }
                    }
                }
            }
            sync_cube();

            let r_tile = (p % 2usize) * 16usize;
            #[unroll]
            for k_sub in 0..4usize {
                let k_off = k_sub * 16usize;
                cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 72usize), 72u32);
                if p < 2usize {
                    cmma::load(
                        &mut b_mat,
                        sh_g.slice(r_tile * 72usize + k_off, 32usize * 72usize),
                        72u32,
                    );
                } else {
                    cmma::load(
                        &mut b_mat,
                        sh_u.slice(r_tile * 72usize + k_off, 32usize * 72usize),
                        72u32,
                    );
                }
                cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
            }
            sync_cube();
        }

        cmma::store(
            sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
            &c_mat,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_cube();

        #[unroll]
        for e in 0..4usize {
            let idx = tid + e * 128usize;
            let m = idx / 32usize;
            let col = idx % 32usize;
            let tile = col / 16usize;
            let cit = col % 16usize;
            let gv = sh_out[tile * 256usize + m * 16usize + cit];
            let uv = sh_out[(2usize + tile) * 256usize + m * 16usize + cit];
            sh_act[idx] = moe_act_val(gv, uv, situ_beta, situ_linear_beta, act_kind);
        }
        sync_cube();

        let qm = tid / 8usize;
        let ql = tid % 8usize;
        if qm < cnt {
            let base4 = qm * 32usize + ql * 4usize;
            let v0 = sh_act[base4];
            let v1 = sh_act[base4 + 1usize];
            let v2 = sh_act[base4 + 2usize];
            let v3 = sh_act[base4 + 3usize];
            let mut amax = f32::max(
                f32::max(f32::abs(v0), f32::abs(v1)),
                f32::max(f32::abs(v2), f32::abs(v3)),
            );
            amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));

            let out_blk = (m_base + qm) * blocks_ff + blk;
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            if ql == 0usize {
                grouped_act_scales[out_blk] = d;
            }
            let q0 = i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
            let q1 = i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));
            let q2 = i32::cast_from(f32::clamp(f32::round(v2 * inv_d), -127.0f32, 127.0f32));
            let q3 = i32::cast_from(f32::clamp(f32::round(v3 * inv_d), -127.0f32, 127.0f32));
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            grouped_act_qs[out_blk * 8usize + ql] = packed;
        }
        sync_cube();
        m_base += 16usize;
    }
}

/// Wave32 FP16 WMMA (`16x16x16`, `BK=64`) Grouped MoE Down projection (`d_ff % 64 == 0`, ~15.2 KiB LDS).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_grouped_down_wmma_bk64_f16_w32_kernel(
    down_qs: &[Vector<u32, Const<4>>],
    down_scales: &[f16],
    grouped_act_qs: &[Vector<u32, Const<4>>],
    grouped_act_scales: &[f32],
    expert_offsets: &[u32],
    sorted_w: &[f32],
    grouped_out: &mut [f32],
    h: u32,
    d_ff: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
) {
    let tile_y = CUBE_POS_X as usize;
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let h_u = h as usize;
    let blocks_ff = (d_ff as usize) / 32usize;
    let k_tiles = (d_ff as usize) / 64usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let exp_row_base = ex * h_u + tile_y * 64usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 72usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 72usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let wr = tid / 2usize;
    let wkv = tid % 2usize;
    let gr = exp_row_base + wr;

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 16usize { 16usize } else { rem };

        let c_mat = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );

        for kt in 0..k_tiles {
            #[unroll]
            for sub in 0..2usize {
                let bk = kt * 2usize + sub;
                if tid < 32usize {
                    let xm = tid / 2usize;
                    let xkv = tid % 2usize;
                    let sh_off = xm * 72usize + sub * 32usize + xkv * 16usize;
                    if xm < cnt {
                        let slot = m_base + xm;
                        let xd = grouped_act_scales[slot * blocks_ff + bk];
                        let xq = grouped_act_qs[(slot * blocks_ff + bk) * 2usize + xkv];
                        #[unroll]
                        for wi in 0..4usize {
                            let qw = xq.extract(wi);
                            #[unroll]
                            for c in 0..4usize {
                                let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                                sh_x[sh_off + wi * 4usize + c] = f16::cast_from(q_f * xd);
                            }
                        }
                    } else {
                        let z = f16::new(0.0f32);
                        #[unroll]
                        for c in 0..16usize {
                            sh_x[sh_off + c] = z;
                        }
                    }
                }

                let wd = f32::cast_from(down_scales[gr * spr_f16 + bk]);
                let wq = down_qs[gr * vec4s_stride + bk * 2usize + wkv];
                let w_sh_off = wr * 72usize + sub * 32usize + wkv * 16usize;
                #[unroll]
                for wi in 0..4usize {
                    let qw = wq.extract(wi);
                    #[unroll]
                    for c in 0..4usize {
                        let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                        sh_w[w_sh_off + wi * 4usize + c] = f16::cast_from(q_f * wd);
                    }
                }
            }
            sync_cube();

            let r_tile = p * 16usize;
            #[unroll]
            for k_sub in 0..4usize {
                let k_off = k_sub * 16usize;
                cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 72usize), 72u32);
                cmma::load(
                    &mut b_mat,
                    sh_w.slice(r_tile * 72usize + k_off, 64usize * 72usize),
                    72u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
            }
            sync_cube();
        }

        cmma::store(
            sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
            &c_mat,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_cube();

        #[unroll]
        for e in 0..8usize {
            let idx = tid + e * 128usize;
            let tm = idx / 64usize;
            let tr = idx % 64usize;
            if tm < cnt {
                let warp = tr / 16usize;
                let col = tr % 16usize;
                let sw = sorted_w[m_base + tm];
                grouped_out[(m_base + tm) * h_u + tile_y * 64usize + tr] =
                    sh_out[warp * 256usize + tm * 16usize + col] * sw;
            }
        }
        sync_cube();
        m_base += 16usize;
    }
}

/// Wave32 FP16 WMMA (`16x16x16`) Grouped MoE Gate + Up + SwiGLU emitting quantized `Q8_1` activations.
/// Grid: `(d_ff / 32, n_experts, 1)`, `CubeDim::new_1d(128)` (`4` Wave32 warps: 0..1=Gate, 2..3=Up).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_grouped_gate_up_swiglu_wmma_f16_w32_kernel(
    gate_qs: &[Vector<u32, Const<4>>],
    gate_scales: &[f16],
    up_qs: &[Vector<u32, Const<4>>],
    up_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    sorted_tok: &[u32],
    expert_offsets: &[u32],
    grouped_act_qs: &mut [u32],
    grouped_act_scales: &mut [f32],
    d_ff: u32,
    h: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    situ_beta: f32,
    situ_linear_beta: f32,
    #[comptime] act_kind: u32,
) {
    let blk = CUBE_POS_X as usize;
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let d_ff_u = d_ff as usize;
    let h_u = h as usize;
    let blocks_h = h_u / 32usize;
    let blocks_ff = d_ff_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let exp_row_base = ex * d_ff_u + blk * 32usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 40usize);
    let mut sh_g = Shared::<[f16]>::new_slice(32usize * 40usize);
    let mut sh_u = Shared::<[f16]>::new_slice(32usize * 40usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);
    let mut sh_act = Shared::<[f32]>::new_slice(16usize * 32usize);
    let mut sh_tok = Shared::<[u32]>::new_slice(16usize);

    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 16usize { 16usize } else { rem };
        if tid < cnt {
            sh_tok[tid] = sorted_tok[m_base + tid];
        }
        sync_cube();

        let c_mat = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );

        for bk in 0..blocks_h {
            if tid < 32usize {
                let xm = tid / 2usize;
                let xkv = tid % 2usize;
                let sh_off = xm * 40usize + xkv * 16usize;
                if xm < cnt {
                    let tok = sh_tok[xm] as usize;
                    let xd = x_scales[tok * blocks_h + bk];
                    let xq = x_qs[(tok * blocks_h + bk) * 2usize + xkv];
                    #[unroll]
                    for wi in 0..4usize {
                        let qw = xq.extract(wi);
                        #[unroll]
                        for c in 0..4usize {
                            let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                            sh_x[sh_off + wi * 4usize + c] = f16::cast_from(q_f * xd);
                        }
                    }
                } else {
                    let z = f16::new(0.0f32);
                    #[unroll]
                    for c in 0..16usize {
                        sh_x[sh_off + c] = z;
                    }
                }
            }

            let is_up = tid >= 64usize;
            let w_loc = tid % 64usize;
            let wr = w_loc / 2usize;
            let wkv = w_loc % 2usize;
            let gr = exp_row_base + wr;
            let w_sh_off = wr * 40usize + wkv * 16usize;
            if is_up {
                let wq = up_qs[gr * vec4s_stride + bk * 2usize + wkv];
                let wd = f32::cast_from(up_scales[gr * spr_f16 + bk]);
                #[unroll]
                for wi in 0..4usize {
                    let qw = wq.extract(wi);
                    #[unroll]
                    for c in 0..4usize {
                        let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                        sh_u[w_sh_off + wi * 4usize + c] = f16::cast_from(q_f * wd);
                    }
                }
            } else {
                let wq = gate_qs[gr * vec4s_stride + bk * 2usize + wkv];
                let wd = f32::cast_from(gate_scales[gr * spr_f16 + bk]);
                #[unroll]
                for wi in 0..4usize {
                    let qw = wq.extract(wi);
                    #[unroll]
                    for c in 0..4usize {
                        let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                        sh_g[w_sh_off + wi * 4usize + c] = f16::cast_from(q_f * wd);
                    }
                }
            }
            sync_cube();

            let r_tile = (p % 2usize) * 16usize;
            #[unroll]
            for k_sub in 0..2usize {
                let k_off = k_sub * 16usize;
                cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 40usize), 40u32);
                if p < 2usize {
                    cmma::load(
                        &mut b_mat,
                        sh_g.slice(r_tile * 40usize + k_off, 32usize * 40usize),
                        40u32,
                    );
                } else {
                    cmma::load(
                        &mut b_mat,
                        sh_u.slice(r_tile * 40usize + k_off, 32usize * 40usize),
                        40u32,
                    );
                }
                cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
            }
            sync_cube();
        }

        cmma::store(
            sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
            &c_mat,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_cube();

        #[unroll]
        for e in 0..4usize {
            let idx = tid + e * 128usize;
            let m = idx / 32usize;
            let col = idx % 32usize;
            let tile = col / 16usize;
            let cit = col % 16usize;
            let gv = sh_out[tile * 256usize + m * 16usize + cit];
            let uv = sh_out[(2usize + tile) * 256usize + m * 16usize + cit];
            sh_act[idx] = moe_act_val(gv, uv, situ_beta, situ_linear_beta, act_kind);
        }
        sync_cube();

        let qm = tid / 8usize;
        let ql = tid % 8usize;
        if qm < cnt {
            let base4 = qm * 32usize + ql * 4usize;
            let v0 = sh_act[base4];
            let v1 = sh_act[base4 + 1usize];
            let v2 = sh_act[base4 + 2usize];
            let v3 = sh_act[base4 + 3usize];
            let mut amax = f32::max(
                f32::max(f32::abs(v0), f32::abs(v1)),
                f32::max(f32::abs(v2), f32::abs(v3)),
            );
            amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));

            let out_blk = (m_base + qm) * blocks_ff + blk;
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            if ql == 0usize {
                grouped_act_scales[out_blk] = d;
            }
            let q0 = i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
            let q1 = i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));
            let q2 = i32::cast_from(f32::clamp(f32::round(v2 * inv_d), -127.0f32, 127.0f32));
            let q3 = i32::cast_from(f32::clamp(f32::round(v3 * inv_d), -127.0f32, 127.0f32));
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            grouped_act_qs[out_blk * 8usize + ql] = packed;
        }
        sync_cube();
        m_base += 16usize;
    }
}

/// Wave32 FP16 WMMA (`16x16x16`) Grouped MoE Down projection + router-weight scaling.
/// Grid: `(h / 64, n_experts, 1)`, `CubeDim::new_1d(128)` (`4` Wave32 warps).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_grouped_down_wmma_f16_w32_kernel(
    down_qs: &[Vector<u32, Const<4>>],
    down_scales: &[f16],
    grouped_act_qs: &[Vector<u32, Const<4>>],
    grouped_act_scales: &[f32],
    expert_offsets: &[u32],
    sorted_w: &[f32],
    grouped_out: &mut [f32],
    h: u32,
    d_ff: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
) {
    let tile_y = CUBE_POS_X as usize;
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let h_u = h as usize;
    let blocks_ff = (d_ff as usize) / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let exp_row_base = ex * h_u + tile_y * 64usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 40usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 16usize { 16usize } else { rem };

        let c_mat = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );

        for bk in 0..blocks_ff {
            if tid < 32usize {
                let xm = tid / 2usize;
                let xkv = tid % 2usize;
                let sh_off = xm * 40usize + xkv * 16usize;
                if xm < cnt {
                    let slot = m_base + xm;
                    let xd = grouped_act_scales[slot * blocks_ff + bk];
                    let xq = grouped_act_qs[(slot * blocks_ff + bk) * 2usize + xkv];
                    #[unroll]
                    for wi in 0..4usize {
                        let qw = xq.extract(wi);
                        #[unroll]
                        for c in 0..4usize {
                            let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                            sh_x[sh_off + wi * 4usize + c] = f16::cast_from(q_f * xd);
                        }
                    }
                } else {
                    let z = f16::new(0.0f32);
                    #[unroll]
                    for c in 0..16usize {
                        sh_x[sh_off + c] = z;
                    }
                }
            }

            let wr = tid / 2usize;
            let wkv = tid % 2usize;
            let gr = exp_row_base + wr;
            let wd = f32::cast_from(down_scales[gr * spr_f16 + bk]);
            let wq = down_qs[gr * vec4s_stride + bk * 2usize + wkv];
            let w_sh_off = wr * 40usize + wkv * 16usize;
            #[unroll]
            for wi in 0..4usize {
                let qw = wq.extract(wi);
                #[unroll]
                for c in 0..4usize {
                    let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                    sh_w[w_sh_off + wi * 4usize + c] = f16::cast_from(q_f * wd);
                }
            }
            sync_cube();

            let r_tile = p * 16usize;
            #[unroll]
            for k_sub in 0..2usize {
                let k_off = k_sub * 16usize;
                cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 40usize), 40u32);
                cmma::load(
                    &mut b_mat,
                    sh_w.slice(r_tile * 40usize + k_off, 64usize * 40usize),
                    40u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
            }
            sync_cube();
        }

        cmma::store(
            sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
            &c_mat,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_cube();

        #[unroll]
        for e in 0..8usize {
            let idx = tid + e * 128usize;
            let tm = idx / 64usize;
            let tr = idx % 64usize;
            if tm < cnt {
                let warp = tr / 16usize;
                let col = tr % 16usize;
                let sw = sorted_w[m_base + tm];
                grouped_out[(m_base + tm) * h_u + tile_y * 64usize + tr] =
                    sh_out[warp * 256usize + tm * 16usize + col] * sw;
            }
        }
        sync_cube();
        m_base += 16usize;
    }
}

/// Atomic-free scatter-reduce `[batch * k_used, h] -> [batch, h]` + optional shared expert gated add.
#[cube(launch_unchecked)]
fn moe_scatter_reduce_shared_kernel(
    grouped_out: &[f32],
    slot_to_sorted: &[u32],
    shared_out: &[f32],
    shared_gate_logit: &[f32],
    out: &mut [f32],
    batch: u32,
    h: u32,
    k_used: u32,
    #[comptime] has_shared: bool,
) {
    let idx = ABSOLUTE_POS as usize;
    let h_u = h as usize;
    let total = (batch as usize) * h_u;
    if idx < total {
        let t = idx / h_u;
        let d = idx % h_u;
        let k_u = k_used as usize;
        let mut acc = 0.0f32;
        for s in 0..k_u {
            let sp = slot_to_sorted[t * k_u + s] as usize;
            acc += grouped_out[sp * h_u + d];
        }
        if has_shared {
            let sg = 1.0f32 / (1.0f32 + f32::exp(-shared_gate_logit[t]));
            acc += shared_out[t * h_u + d] * sg;
        }
        out[idx] = acc;
    }
}

/// F32 packed MoE fallback Stage 1: Gate + Up + SwiGLU for arbitrary `[d_ff, h]`.
/// Grid: `(d_ff, k_used, batch)`, `CubeDim::new_1d(64)` (1 Wave64 per output row).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_gate_up_swiglu_f32_kernel(
    gate_w: &[f32],
    up_w: &[f32],
    x: &[f32],
    top_idx: &[u32],
    act_f32: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    p0: f32,
    p1: f32,
    #[comptime] act_kind: u32,
) {
    let row = CUBE_POS_X as usize;
    let slot = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let d_ff_u = d_ff as usize;
    let h_u = h as usize;
    let k_u = k_used as usize;
    let lane = UNIT_POS_PLANE as usize;
    let ex = top_idx[t * k_u + slot] as usize;
    let w_off = (ex * d_ff_u + row) * h_u;
    let x_off = t * h_u;

    let mut sg = 0.0f32;
    let mut su = 0.0f32;
    let mut c = lane;
    while c < h_u {
        let xv = x[x_off + c];
        sg = fma(gate_w[w_off + c], xv, sg);
        su = fma(up_w[w_off + c], xv, su);
        c += PLANE_DIM as usize;
    }
    let fg = plane_sum(sg);
    let fu = plane_sum(su);
    if lane == 0usize {
        act_f32[(t * k_u + slot) * d_ff_u + row] = moe_act_val(fg, fu, p0, p1, act_kind);
    }
}

/// F32 packed MoE fallback Stage 2: Down + weighted reduce + optional shared expert.
/// Grid: `(h, batch, 1)`, `CubeDim::new_1d(64)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_down_weighted_f32_kernel(
    down_w: &[f32],
    act_f32: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    shared_gate_logit: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    #[comptime] has_shared: bool,
) {
    let row = CUBE_POS_X as usize;
    let t = CUBE_POS_Y as usize;
    let h_u = h as usize;
    let d_ff_u = d_ff as usize;
    let k_u = k_used as usize;
    let lane = UNIT_POS_PLANE as usize;

    let mut acc = 0.0f32;
    for slot in 0..k_u {
        let w_ex = top_w[t * k_u + slot];
        let mut partial = 0.0f32;
        if w_ex > 0.0f32 {
            let ex = top_idx[t * k_u + slot] as usize;
            let w_off = (ex * h_u + row) * d_ff_u;
            let a_off = (t * k_u + slot) * d_ff_u;
            let mut c = lane;
            while c < d_ff_u {
                partial = fma(down_w[w_off + c], act_f32[a_off + c], partial);
                c += PLANE_DIM as usize;
            }
        }
        acc += w_ex * plane_sum(partial);
    }

    if lane == 0usize {
        if has_shared {
            let sg = 1.0f32 / (1.0f32 + f32::exp(-shared_gate_logit[t]));
            acc += shared_out[t * h_u + row] * sg;
        }
        out[t * h_u + row] = acc;
    }
}

/// Run 100% GPU softmax top-k selection (zero host sync).
#[allow(clippy::too_many_arguments)]
pub fn moe_topk_softmax(
    dev: &UmaDevice,
    router_logits: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    k_used: usize,
    renorm: bool,
    weight_scale: f32,
) {
    moe_topk_softmax_with_skip(
        dev,
        router_logits,
        top_idx,
        top_w,
        batch,
        n_experts,
        k_used,
        renorm,
        weight_scale,
        0.0,
    );
}

/// Run 100% GPU softmax top-k selection with optional Strata tail skipping (`tail_skip_ratio`).
/// When `tail_skip_ratio > 0.0` and `k_used > 1`, routed slots after slot 0 with
/// `weight < top_weight * tail_skip_ratio` are zeroed before renormalization and skipped during down-proj.
#[allow(clippy::too_many_arguments)]
pub fn moe_topk_softmax_with_skip(
    dev: &UmaDevice,
    router_logits: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    k_used: usize,
    renorm: bool,
    weight_scale: f32,
    tail_skip_ratio: f32,
) {
    moe_topk_softmax_dispatch(
        dev,
        router_logits,
        top_idx,
        top_w,
        top_w,
        batch,
        n_experts,
        n_experts,
        k_used,
        renorm,
        weight_scale,
        tail_skip_ratio,
        false,
    );
}

/// Run 100% GPU softmax top-k selection with strided router logits and fused shared gate copy.
#[allow(clippy::too_many_arguments)]
pub fn moe_topk_softmax_with_skip_and_shared_gate(
    dev: &UmaDevice,
    router_logits: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_gate_out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    k_used: usize,
    renorm: bool,
    weight_scale: f32,
    tail_skip_ratio: f32,
) {
    moe_topk_softmax_dispatch(
        dev,
        router_logits,
        top_idx,
        top_w,
        shared_gate_out,
        batch,
        n_experts,
        n_experts + 1,
        k_used,
        renorm,
        weight_scale,
        tail_skip_ratio,
        true,
    );
}

#[allow(clippy::too_many_arguments)]
fn moe_topk_softmax_dispatch(
    dev: &UmaDevice,
    router_logits: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_gate_out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    logits_stride: usize,
    k_used: usize,
    renorm: bool,
    weight_scale: f32,
    tail_skip_ratio: f32,
    write_shared_gate: bool,
) {
    assert!(
        n_experts <= MAX_EXPERTS_GPU && k_used <= MAX_TOPK_GPU && k_used <= n_experts,
        "moe_topk_softmax unsupported shape: batch={batch}, n_experts={n_experts}, k_used={k_used}"
    );
    if dev.profile.plane_dim == 64 && n_experts <= 256 {
        unsafe {
            moe_topk_softmax_w64_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, 1, 1),
                CubeDim::new_1d(64),
                router_logits.as_arg(),
                top_idx.as_arg(),
                top_w.as_arg(),
                shared_gate_out.as_arg(),
                n_experts as u32,
                logits_stride as u32,
                k_used as u32,
                weight_scale,
                tail_skip_ratio,
                renorm,
                write_shared_gate,
            );
        }
        dev.record_launch();
        return;
    }
    if dev.has_fixed_plane_dim(32) && n_experts <= 256 {
        unsafe {
            moe_topk_softmax_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, 1, 1),
                CubeDim::new_1d(32),
                router_logits.as_arg(),
                top_idx.as_arg(),
                top_w.as_arg(),
                shared_gate_out.as_arg(),
                n_experts as u32,
                logits_stride as u32,
                k_used as u32,
                weight_scale,
                tail_skip_ratio,
                renorm,
                write_shared_gate,
            );
        }
        dev.record_launch();
        return;
    }
    unsafe {
        moe_topk_softmax_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(256),
            router_logits.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            shared_gate_out.as_arg(),
            n_experts as u32,
            logits_stride as u32,
            k_used as u32,
            weight_scale,
            tail_skip_ratio,
            renorm,
            write_shared_gate,
        );
    }
    dev.record_launch();
}

/// Direct batched (`1 <= batch <= 16`) GPU Q8_0 x Q8_1 MoE forward + optional fused gated shared expert add.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_q8_0_direct(
    dev: &UmaDevice,
    gate_qs: &GpuBuffer,
    gate_scales: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    down_qs: &GpuBuffer,
    down_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_qs: &GpuBuffer,
    act_scales: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_qs_row_stride_u32: usize,
    gu_scales_per_row_u32: usize,
    down_qs_row_stride_u32: usize,
    down_scales_per_row_u32: usize,
) {
    moe_forward_q8_0_direct_act(
        dev,
        gate_qs,
        gate_scales,
        up_qs,
        up_scales,
        down_qs,
        down_scales,
        x_qs,
        x_scales,
        top_idx,
        top_w,
        act_qs,
        act_scales,
        shared_out,
        out,
        batch,
        h,
        d_ff,
        k_used,
        gu_qs_row_stride_u32,
        gu_scales_per_row_u32,
        down_qs_row_stride_u32,
        down_scales_per_row_u32,
        0,
        0.0,
        0.0,
    );
}

/// Direct batched (`1 <= batch <= 16`) GPU Q8_0 x Q8_1 MoE forward with configurable activation (`0`=SwiGLU, `2`=SiTU).
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_q8_0_direct_act(
    dev: &UmaDevice,
    gate_qs: &GpuBuffer,
    gate_scales: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    down_qs: &GpuBuffer,
    down_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_qs: &GpuBuffer,
    act_scales: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_qs_row_stride_u32: usize,
    gu_scales_per_row_u32: usize,
    down_qs_row_stride_u32: usize,
    down_scales_per_row_u32: usize,
    act_kind: u32,
    situ_beta: f32,
    situ_linear_beta: f32,
) {
    assert!(
        d_ff.is_multiple_of(32) && h.is_multiple_of(32),
        "moe_forward_q8_0_direct requires h % 32 == 0 and d_ff % 32 == 0"
    );
    let blocks_ff = (d_ff / 32) as u32;
    unsafe {
        moe_gate_up_swiglu_q8_0_q8_1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(blocks_ff, k_used as u32, batch as u32),
            CubeDim::new_1d(256),
            gate_qs.as_vec4_arg(),
            gate_scales.as_f16_arg(),
            up_qs.as_vec4_arg(),
            up_scales.as_f16_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            top_idx.as_arg(),
            act_qs.as_arg(),
            act_scales.as_arg(),
            d_ff as u32,
            h as u32,
            gu_qs_row_stride_u32 as u32,
            gu_scales_per_row_u32 as u32,
            k_used as u32,
            situ_beta,
            situ_linear_beta,
            act_kind,
        );
    }
    dev.record_launch();

    let (has_shared, sh_out, sh_gate) = match shared_out {
        Some((so, sg)) => (true, so, sg),
        None => (false, out, out),
    };

    if d_ff == 512 && (dev.profile.plane_dim == 64 || dev.profile.plane_dim == 32) {
        let h_blocks = h.div_ceil(16) as u32;
        unsafe {
            moe_down_weighted_512_q8_0_q8_1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h_blocks, batch as u32, 1),
                CubeDim::new_1d(256),
                down_qs.as_vec4_arg(),
                down_scales.as_f16_arg(),
                act_qs.as_vec4_arg(),
                act_scales.as_arg(),
                top_idx.as_arg(),
                top_w.as_arg(),
                sh_out.as_arg(),
                sh_gate.as_arg(),
                out.as_arg(),
                h as u32,
                k_used as u32,
                down_qs_row_stride_u32 as u32,
                down_scales_per_row_u32 as u32,
                has_shared,
            );
        }
        dev.record_launch();
    } else {
        let n_planes = (256u32 / dev.profile.plane_dim) as usize;
        let h_blocks = h.div_ceil(n_planes) as u32;
        unsafe {
            moe_down_weighted_generic_q8_0_q8_1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h_blocks, batch as u32, 1),
                CubeDim::new_1d(256),
                down_qs.as_vec4_arg(),
                down_scales.as_f16_arg(),
                act_qs.as_vec4_arg(),
                act_scales.as_arg(),
                top_idx.as_arg(),
                top_w.as_arg(),
                sh_out.as_arg(),
                sh_gate.as_arg(),
                out.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                down_qs_row_stride_u32 as u32,
                down_scales_per_row_u32 as u32,
                has_shared,
            );
        }
        dev.record_launch();
    }
}

/// Bucket-sorted grouped prefill (`batch > 16`) GPU Q8_0 x Q8_1 MoE forward + optional shared expert.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_q8_0_grouped(
    dev: &UmaDevice,
    gate_qs: &GpuBuffer,
    gate_scales: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    down_qs: &GpuBuffer,
    down_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_x_qs: &GpuBuffer,
    grouped_x_scales: &GpuBuffer,
    grouped_act_qs: &GpuBuffer,
    grouped_act_scales: &GpuBuffer,
    grouped_out: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_qs_row_stride_u32: usize,
    gu_scales_per_row_u32: usize,
    down_qs_row_stride_u32: usize,
    down_scales_per_row_u32: usize,
) {
    moe_forward_q8_0_grouped_impl(
        dev,
        gate_qs,
        gate_scales,
        up_qs,
        up_scales,
        down_qs,
        down_scales,
        x_qs,
        x_scales,
        top_idx,
        top_w,
        expert_offsets,
        sorted_tok,
        sorted_w,
        slot_to_sorted,
        grouped_x_qs,
        grouped_x_scales,
        grouped_act_qs,
        grouped_act_scales,
        grouped_out,
        shared_out,
        out,
        batch,
        n_experts,
        h,
        d_ff,
        k_used,
        gu_qs_row_stride_u32,
        gu_scales_per_row_u32,
        down_qs_row_stride_u32,
        down_scales_per_row_u32,
        should_use_wmma_grouped_moe(dev, batch, n_experts, k_used),
        0,
        0.0,
        0.0,
    );
}

/// Bucket-sorted grouped prefill (`batch > 16`) GPU Q8_0 x Q8_1 MoE forward with configurable activation (`0`=SwiGLU, `2`=SiTU).
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_q8_0_grouped_act(
    dev: &UmaDevice,
    gate_qs: &GpuBuffer,
    gate_scales: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    down_qs: &GpuBuffer,
    down_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_x_qs: &GpuBuffer,
    grouped_x_scales: &GpuBuffer,
    grouped_act_qs: &GpuBuffer,
    grouped_act_scales: &GpuBuffer,
    grouped_out: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_qs_row_stride_u32: usize,
    gu_scales_per_row_u32: usize,
    down_qs_row_stride_u32: usize,
    down_scales_per_row_u32: usize,
    act_kind: u32,
    situ_beta: f32,
    situ_linear_beta: f32,
) {
    moe_forward_q8_0_grouped_impl(
        dev,
        gate_qs,
        gate_scales,
        up_qs,
        up_scales,
        down_qs,
        down_scales,
        x_qs,
        x_scales,
        top_idx,
        top_w,
        expert_offsets,
        sorted_tok,
        sorted_w,
        slot_to_sorted,
        grouped_x_qs,
        grouped_x_scales,
        grouped_act_qs,
        grouped_act_scales,
        grouped_out,
        shared_out,
        out,
        batch,
        n_experts,
        h,
        d_ff,
        k_used,
        gu_qs_row_stride_u32,
        gu_scales_per_row_u32,
        down_qs_row_stride_u32,
        down_scales_per_row_u32,
        should_use_wmma_grouped_moe(dev, batch, n_experts, k_used),
        act_kind,
        situ_beta,
        situ_linear_beta,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn moe_forward_q8_0_grouped_no_wmma(
    dev: &UmaDevice,
    gate_qs: &GpuBuffer,
    gate_scales: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    down_qs: &GpuBuffer,
    down_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_x_qs: &GpuBuffer,
    grouped_x_scales: &GpuBuffer,
    grouped_act_qs: &GpuBuffer,
    grouped_act_scales: &GpuBuffer,
    grouped_out: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_qs_row_stride_u32: usize,
    gu_scales_per_row_u32: usize,
    down_qs_row_stride_u32: usize,
    down_scales_per_row_u32: usize,
) {
    moe_forward_q8_0_grouped_impl(
        dev,
        gate_qs,
        gate_scales,
        up_qs,
        up_scales,
        down_qs,
        down_scales,
        x_qs,
        x_scales,
        top_idx,
        top_w,
        expert_offsets,
        sorted_tok,
        sorted_w,
        slot_to_sorted,
        grouped_x_qs,
        grouped_x_scales,
        grouped_act_qs,
        grouped_act_scales,
        grouped_out,
        shared_out,
        out,
        batch,
        n_experts,
        h,
        d_ff,
        k_used,
        gu_qs_row_stride_u32,
        gu_scales_per_row_u32,
        down_qs_row_stride_u32,
        down_scales_per_row_u32,
        false,
        0,
        0.0,
        0.0,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn moe_forward_q8_0_grouped_force_wmma(
    dev: &UmaDevice,
    gate_qs: &GpuBuffer,
    gate_scales: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    down_qs: &GpuBuffer,
    down_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_x_qs: &GpuBuffer,
    grouped_x_scales: &GpuBuffer,
    grouped_act_qs: &GpuBuffer,
    grouped_act_scales: &GpuBuffer,
    grouped_out: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_qs_row_stride_u32: usize,
    gu_scales_per_row_u32: usize,
    down_qs_row_stride_u32: usize,
    down_scales_per_row_u32: usize,
) {
    moe_forward_q8_0_grouped_impl(
        dev,
        gate_qs,
        gate_scales,
        up_qs,
        up_scales,
        down_qs,
        down_scales,
        x_qs,
        x_scales,
        top_idx,
        top_w,
        expert_offsets,
        sorted_tok,
        sorted_w,
        slot_to_sorted,
        grouped_x_qs,
        grouped_x_scales,
        grouped_act_qs,
        grouped_act_scales,
        grouped_out,
        shared_out,
        out,
        batch,
        n_experts,
        h,
        d_ff,
        k_used,
        gu_qs_row_stride_u32,
        gu_scales_per_row_u32,
        down_qs_row_stride_u32,
        down_scales_per_row_u32,
        true,
        0,
        0.0,
        0.0,
    );
}

#[allow(clippy::too_many_arguments)]
fn moe_forward_q8_0_grouped_impl(
    dev: &UmaDevice,
    gate_qs: &GpuBuffer,
    gate_scales: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    down_qs: &GpuBuffer,
    down_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_x_qs: &GpuBuffer,
    grouped_x_scales: &GpuBuffer,
    grouped_act_qs: &GpuBuffer,
    grouped_act_scales: &GpuBuffer,
    grouped_out: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_qs_row_stride_u32: usize,
    gu_scales_per_row_u32: usize,
    down_qs_row_stride_u32: usize,
    down_scales_per_row_u32: usize,
    enable_wmma: bool,
    act_kind: u32,
    situ_beta: f32,
    situ_linear_beta: f32,
) {
    let total_slots = batch * k_used;
    unsafe {
        moe_bucket_sort_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(256),
            top_idx.as_arg(),
            top_w.as_arg(),
            expert_offsets.as_arg(),
            sorted_tok.as_arg(),
            sorted_w.as_arg(),
            slot_to_sorted.as_arg(),
            total_slots as u32,
            n_experts as u32,
            k_used as u32,
        );
    }
    dev.record_launch();

    let use_h2048_fast = h == 2048
        && d_ff.is_multiple_of(32)
        && (dev.profile.plane_dim == 64 || dev.profile.plane_dim == 32)
        && gate_qs.len.is_multiple_of(4)
        && up_qs.len.is_multiple_of(4)
        && x_qs.len.is_multiple_of(4)
        && gu_qs_row_stride_u32.is_multiple_of(4);
    let use_d512_fast = d_ff == 512
        && h.is_multiple_of(64)
        && (dev.profile.plane_dim == 64 || dev.profile.plane_dim == 32)
        && down_qs.len.is_multiple_of(4)
        && grouped_act_qs.len.is_multiple_of(4)
        && down_qs_row_stride_u32.is_multiple_of(4);

    let use_wmma_w32 = dev.profile.plane_dim == 32
        && dev.supports_cmma_f16_f32
        && enable_wmma
        && h.is_multiple_of(32)
        && d_ff.is_multiple_of(32)
        && x_qs.len.is_multiple_of(4)
        && gate_qs.len.is_multiple_of(4)
        && up_qs.len.is_multiple_of(4)
        && gu_qs_row_stride_u32.is_multiple_of(4);
    let use_wmma_down_w32 = use_wmma_w32
        && h.is_multiple_of(64)
        && down_qs.len.is_multiple_of(4)
        && grouped_act_qs.len.is_multiple_of(4)
        && down_qs_row_stride_u32.is_multiple_of(4);

    if !use_h2048_fast && !use_wmma_w32 {
        let blocks_h = (h / 32) as u32;
        unsafe {
            moe_gather_q8_1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_slots as u32, 1, 1),
                CubeDim::new_1d(256),
                x_qs.as_arg(),
                x_scales.as_arg(),
                sorted_tok.as_arg(),
                grouped_x_qs.as_arg(),
                grouped_x_scales.as_arg(),
                blocks_h,
            );
        }
        dev.record_launch();
    }

    let blocks_ff = (d_ff / 32) as u32;
    if use_wmma_w32 && h.is_multiple_of(64) {
        unsafe {
            moe_grouped_gate_up_swiglu_wmma_bk64_f16_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(blocks_ff, n_experts as u32, 1),
                CubeDim::new_1d(128),
                gate_qs.as_vec4_arg(),
                gate_scales.as_f16_arg(),
                up_qs.as_vec4_arg(),
                up_scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                sorted_tok.as_arg(),
                expert_offsets.as_arg(),
                grouped_act_qs.as_arg(),
                grouped_act_scales.as_arg(),
                d_ff as u32,
                h as u32,
                gu_qs_row_stride_u32 as u32,
                gu_scales_per_row_u32 as u32,
                situ_beta,
                situ_linear_beta,
                act_kind,
            );
        }
    } else if use_wmma_w32 {
        unsafe {
            moe_grouped_gate_up_swiglu_wmma_f16_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(blocks_ff, n_experts as u32, 1),
                CubeDim::new_1d(128),
                gate_qs.as_vec4_arg(),
                gate_scales.as_f16_arg(),
                up_qs.as_vec4_arg(),
                up_scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                sorted_tok.as_arg(),
                expert_offsets.as_arg(),
                grouped_act_qs.as_arg(),
                grouped_act_scales.as_arg(),
                d_ff as u32,
                h as u32,
                gu_qs_row_stride_u32 as u32,
                gu_scales_per_row_u32 as u32,
                situ_beta,
                situ_linear_beta,
                act_kind,
            );
        }
    } else if use_h2048_fast {
        if dev.profile.plane_dim == 32 {
            unsafe {
                moe_grouped_gate_up_swiglu_h2048_w32_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(blocks_ff, n_experts as u32, 1),
                    CubeDim::new_1d(256),
                    gate_qs.as_vec4_arg(),
                    gate_scales.as_f16_arg(),
                    up_qs.as_vec4_arg(),
                    up_scales.as_f16_arg(),
                    x_qs.as_vec4_arg(),
                    x_scales.as_arg(),
                    sorted_tok.as_arg(),
                    expert_offsets.as_arg(),
                    grouped_act_qs.as_arg(),
                    grouped_act_scales.as_arg(),
                    d_ff as u32,
                    h as u32,
                    gu_qs_row_stride_u32 as u32,
                    gu_scales_per_row_u32 as u32,
                    situ_beta,
                    situ_linear_beta,
                    act_kind,
                );
            }
        } else {
            unsafe {
                moe_grouped_gate_up_swiglu_h2048_w64_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(blocks_ff, n_experts as u32, 1),
                    CubeDim::new_1d(256),
                    gate_qs.as_vec4_arg(),
                    gate_scales.as_f16_arg(),
                    up_qs.as_vec4_arg(),
                    up_scales.as_f16_arg(),
                    x_qs.as_vec4_arg(),
                    x_scales.as_arg(),
                    sorted_tok.as_arg(),
                    expert_offsets.as_arg(),
                    grouped_act_qs.as_arg(),
                    grouped_act_scales.as_arg(),
                    d_ff as u32,
                    h as u32,
                    gu_qs_row_stride_u32 as u32,
                    gu_scales_per_row_u32 as u32,
                    situ_beta,
                    situ_linear_beta,
                    act_kind,
                );
            }
        }
    } else {
        unsafe {
            moe_grouped_gate_up_swiglu_q8_0_q8_1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(blocks_ff, n_experts as u32, 1),
                CubeDim::new_1d(256),
                gate_qs.as_vec4_arg(),
                gate_scales.as_f16_arg(),
                up_qs.as_vec4_arg(),
                up_scales.as_f16_arg(),
                grouped_x_qs.as_vec4_arg(),
                grouped_x_scales.as_arg(),
                expert_offsets.as_arg(),
                grouped_act_qs.as_arg(),
                grouped_act_scales.as_arg(),
                d_ff as u32,
                h as u32,
                gu_qs_row_stride_u32 as u32,
                gu_scales_per_row_u32 as u32,
                situ_beta,
                situ_linear_beta,
                act_kind,
            );
        }
    }
    dev.record_launch();

    if use_wmma_down_w32 && d_ff.is_multiple_of(64) {
        let h_tiles64 = (h / 64) as u32;
        unsafe {
            moe_grouped_down_wmma_bk64_f16_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h_tiles64, n_experts as u32, 1),
                CubeDim::new_1d(128),
                down_qs.as_vec4_arg(),
                down_scales.as_f16_arg(),
                grouped_act_qs.as_vec4_arg(),
                grouped_act_scales.as_arg(),
                expert_offsets.as_arg(),
                sorted_w.as_arg(),
                grouped_out.as_arg(),
                h as u32,
                d_ff as u32,
                down_qs_row_stride_u32 as u32,
                down_scales_per_row_u32 as u32,
            );
        }
    } else if use_wmma_down_w32 {
        let h_tiles64 = (h / 64) as u32;
        unsafe {
            moe_grouped_down_wmma_f16_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h_tiles64, n_experts as u32, 1),
                CubeDim::new_1d(128),
                down_qs.as_vec4_arg(),
                down_scales.as_f16_arg(),
                grouped_act_qs.as_vec4_arg(),
                grouped_act_scales.as_arg(),
                expert_offsets.as_arg(),
                sorted_w.as_arg(),
                grouped_out.as_arg(),
                h as u32,
                d_ff as u32,
                down_qs_row_stride_u32 as u32,
                down_scales_per_row_u32 as u32,
            );
        }
    } else if use_d512_fast {
        let h_tiles64 = (h / 64) as u32;
        unsafe {
            moe_grouped_down_d512_w64_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h_tiles64, n_experts as u32, 1),
                CubeDim::new_1d(256),
                down_qs.as_vec4_arg(),
                down_scales.as_f16_arg(),
                grouped_act_qs.as_vec4_arg(),
                grouped_act_scales.as_arg(),
                expert_offsets.as_arg(),
                sorted_w.as_arg(),
                grouped_out.as_arg(),
                h as u32,
                down_qs_row_stride_u32 as u32,
                down_scales_per_row_u32 as u32,
            );
        }
    } else {
        let h_tiles = h.div_ceil(16) as u32;
        unsafe {
            moe_grouped_down_q8_0_q8_1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h_tiles, n_experts as u32, 1),
                CubeDim::new_1d(256),
                down_qs.as_vec4_arg(),
                down_scales.as_f16_arg(),
                grouped_act_qs.as_vec4_arg(),
                grouped_act_scales.as_arg(),
                expert_offsets.as_arg(),
                sorted_w.as_arg(),
                grouped_out.as_arg(),
                h as u32,
                d_ff as u32,
                down_qs_row_stride_u32 as u32,
                down_scales_per_row_u32 as u32,
            );
        }
    }
    dev.record_launch();

    let (has_shared, sh_out, sh_gate) = match shared_out {
        Some((so, sg)) => (true, so, sg),
        None => (false, out, out),
    };
    let cubes = (batch * h).div_ceil(256) as u32;
    unsafe {
        moe_scatter_reduce_shared_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            grouped_out.as_arg(),
            slot_to_sorted.as_arg(),
            sh_out.as_arg(),
            sh_gate.as_arg(),
            out.as_arg(),
            batch as u32,
            h as u32,
            k_used as u32,
            has_shared,
        );
    }
    dev.record_launch();
}

/// F32 packed MoE forward (zero CPU sync, used for F32/BF16/F16 synthetic unit tests).
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_f32_packed(
    dev: &UmaDevice,
    gate_w: &GpuBuffer,
    up_w: &GpuBuffer,
    down_w: &GpuBuffer,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_f32: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    moe_forward_f32_packed_act(
        dev, gate_w, up_w, down_w, x, top_idx, top_w, act_f32, shared_out, out, batch, h, d_ff,
        k_used, 0.0f32, 0.0f32, 0u32,
    );
}

/// F32 packed MoE forward with selectable Stage-1 activation (`0`=SwiGLU, `1`=SwiGLU-OAI, `2`=SiTU).
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_f32_packed_act(
    dev: &UmaDevice,
    gate_w: &GpuBuffer,
    up_w: &GpuBuffer,
    down_w: &GpuBuffer,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_f32: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    p0: f32,
    p1: f32,
    act_kind: u32,
) {
    let pdim = dev.profile.plane_dim;
    unsafe {
        moe_gate_up_swiglu_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff as u32, k_used as u32, batch as u32),
            CubeDim::new_1d(pdim),
            gate_w.as_arg(),
            up_w.as_arg(),
            x.as_arg(),
            top_idx.as_arg(),
            act_f32.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            p0,
            p1,
            act_kind,
        );
    }
    dev.record_launch();

    let (has_shared, sh_out, sh_gate) = match shared_out {
        Some((so, sg)) => (true, so, sg),
        None => (false, out, out),
    };
    unsafe {
        moe_down_weighted_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h as u32, batch as u32, 1),
            CubeDim::new_1d(pdim),
            down_w.as_arg(),
            act_f32.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_out.as_arg(),
            sh_gate.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            has_shared,
        );
    }
    dev.record_launch();
}

// ============================================================================
// Step 4 MoE Kernels: GPU Sigmoid+Bias Top-K & Zero-Drain U3_TMAC_64 / U2_TMAC
// ============================================================================

#[cube]
#[inline]
fn moe_router_score(logit: f32, #[comptime] score_mode: u32) -> f32 {
    if score_mode == 0u32 {
        1.0f32 / (1.0f32 + f32::exp(-logit))
    } else {
        let sp = f32::max(logit, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(logit)));
        f32::sqrt(f32::max(sp, 0.0f32))
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_topk_sigmoid_bias_kernel(
    logits: &[f32],
    bias: &[f32],
    top_idx: &mut [u32],
    top_w: &mut [f32],
    n_experts: u32,
    k_used: u32,
    weight_scale: f32,
    #[comptime] has_bias: bool,
    #[comptime] renorm: bool,
    #[comptime] score_mode: u32,
) {
    let t = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let n_exp = n_experts as usize;
    let k_u = k_used as usize;
    let row_off = t * n_exp;

    let mut sh_scores = Shared::<[f32]>::new_slice(MAX_EXPERTS_GPU);
    let mut sh_probs = Shared::<[f32]>::new_slice(MAX_EXPERTS_GPU);

    let mut e = tid;
    while e < n_exp {
        let p = moe_router_score(logits[row_off + e], score_mode);
        sh_probs[e] = p;
        sh_scores[e] = if has_bias { p + bias[e] } else { p };
        e += cdim;
    }
    sync_cube();

    let mut sh_bval = Shared::<[f32]>::new_slice(256usize);
    let mut sh_bidx = Shared::<[u32]>::new_slice(256usize);
    let mut sh_pick_w = Shared::<[f32]>::new_slice(MAX_TOPK_GPU);
    let mut sh_pick_i = Shared::<[u32]>::new_slice(MAX_TOPK_GPU);

    for slot in 0..k_u {
        let mut best_v = f32::new(-1.0e30_f32);
        let mut best_i = 0u32;
        let mut ei = tid;
        while ei < n_exp {
            let v = sh_scores[ei];
            let i_u = ei as u32;
            if v > best_v || (v == best_v && i_u < best_i) {
                best_v = v;
                best_i = i_u;
            }
            ei += cdim;
        }
        sh_bval[tid] = best_v;
        sh_bidx[tid] = best_i;
        sync_cube();

        let mut stride = cdim / 2usize;
        while stride > 0usize {
            if tid < stride {
                let rv = sh_bval[tid + stride];
                let lv = sh_bval[tid];
                let ri = sh_bidx[tid + stride];
                let li = sh_bidx[tid];
                if rv > lv || (rv == lv && ri < li) {
                    sh_bval[tid] = rv;
                    sh_bidx[tid] = ri;
                }
            }
            sync_cube();
            stride /= 2usize;
        }

        if tid == 0usize {
            let chosen_i = sh_bidx[0] as usize;
            sh_pick_i[slot] = sh_bidx[0];
            sh_pick_w[slot] = sh_probs[chosen_i];
            sh_scores[chosen_i] = f32::new(-1.0e30_f32);
        }
        sync_cube();
    }

    if tid == 0usize {
        let mut w_sum = 0.0f32;
        for slot in 0..k_u {
            w_sum += sh_pick_w[slot];
        }
        let scale = if renorm && k_u > 1usize {
            weight_scale / f32::max(w_sum, 1.0e-9_f32)
        } else {
            weight_scale
        };
        let out_base = t * k_u;
        for slot in 0..k_u {
            top_idx[out_base + slot] = sh_pick_i[slot];
            top_w[out_base + slot] = sh_pick_w[slot] * scale;
        }
    }
}

/// Barrier-free 1-Wave32 top-K sigmoid+bias kernel for `n_experts <= 256` (`plane_dim == 32`).
/// Each lane keeps up to 8 experts in registers and selects top-K using `plane_max`/`plane_sum`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_topk_sigmoid_bias_w32_kernel(
    logits: &[f32],
    bias: &[f32],
    top_idx: &mut [u32],
    top_w: &mut [f32],
    n_experts: u32,
    k_used: u32,
    weight_scale: f32,
    #[comptime] has_bias: bool,
    #[comptime] renorm: bool,
    #[comptime] score_mode: u32,
) {
    let t = CUBE_POS_X as usize;
    let tid = UNIT_POS_PLANE as usize;
    let n_exp = n_experts as usize;
    let k_u = k_used as usize;
    let row_off = t * n_exp;
    let out_base = t * k_u;

    let mut local_p = Array::<f32>::new(8usize);
    let mut local_s = Array::<f32>::new(8usize);
    let mut sel_w = Array::<f32>::new(MAX_TOPK_GPU);

    for j in 0..8usize {
        let ei = j * 32usize + tid;
        if ei < n_exp {
            let p = moe_router_score(logits[row_off + ei], score_mode);
            local_p[j] = p;
            local_s[j] = if has_bias { p + bias[ei] } else { p };
        } else {
            local_p[j] = 0.0f32;
            local_s[j] = f32::new(-1.0e30_f32);
        }
    }

    let mut w_sum = 0.0f32;
    for slot in 0..k_u {
        let mut best_v = f32::new(-1.0e30_f32);
        let mut best_j = 0usize;
        for j in 0..8usize {
            let v = local_s[j];
            if v > best_v {
                best_v = v;
                best_j = j;
            }
        }
        let best_ei = best_j * 32usize + tid;
        let global_max = plane_max(best_v);
        let score_tie = if best_v == global_max && best_ei < n_exp {
            f32::cast_from(512usize - best_ei)
        } else {
            0.0f32
        };
        let best_tie = plane_max(score_tie);
        let winner = best_v == global_max && best_ei < n_exp && score_tie == best_tie;

        let chosen_p = plane_sum(if winner { local_p[best_j] } else { 0.0f32 });
        if winner {
            top_idx[out_base + slot] = best_ei as u32;
            local_s[best_j] = f32::new(-1.0e30_f32);
        }
        sel_w[slot] = chosen_p;
        w_sum += chosen_p;
    }

    if tid == 0usize {
        let scale = if renorm && k_u > 1usize {
            weight_scale / f32::max(w_sum, 1.0e-9_f32)
        } else {
            weight_scale
        };
        for slot in 0..k_u {
            top_w[out_base + slot] = sel_w[slot] * scale;
        }
    }
}

/// Fused `B=1` F32 Router-GEMV + Sigmoid+Bias + Top-K selection (`n_experts <= 512`, 1 launch).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_router_gemv_topk_sigmoid_bias_b1_kernel(
    router_w: &[f32],
    x: &[f32],
    bias: &[f32],
    top_idx: &mut [u32],
    top_w: &mut [f32],
    n_experts: u32,
    h: u32,
    k_used: u32,
    weight_scale: f32,
    #[comptime] has_bias: bool,
    #[comptime] renorm: bool,
    #[comptime] score_mode: u32,
) {
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let n_exp = n_experts as usize;
    let h_u = h as usize;
    let k_u = k_used as usize;

    let mut sh_scores = Shared::<[f32]>::new_slice(MAX_EXPERTS_GPU);
    let mut sh_probs = Shared::<[f32]>::new_slice(MAX_EXPERTS_GPU);
    let mut sh_bval = Shared::<[f32]>::new_slice(256usize);
    let mut sh_bidx = Shared::<[u32]>::new_slice(256usize);
    let mut sh_pick_w = Shared::<[f32]>::new_slice(MAX_TOPK_GPU);
    let mut sh_pick_i = Shared::<[u32]>::new_slice(MAX_TOPK_GPU);

    let mut e = p;
    while e < n_exp {
        let row_off = e * h_u;
        let mut acc = 0.0f32;
        let mut k = lane;
        while k < h_u {
            acc = fma(router_w[row_off + k], x[k], acc);
            k += stride;
        }
        let logit = plane_sum(acc);
        if lane == 0usize {
            let pr = moe_router_score(logit, score_mode);
            sh_probs[e] = pr;
            sh_scores[e] = if has_bias { pr + bias[e] } else { pr };
        }
        e += n_planes;
    }
    sync_cube();

    for slot in 0..k_u {
        let mut best_v = f32::new(-1.0e30_f32);
        let mut best_i = 0u32;
        let mut ei = tid;
        while ei < n_exp {
            let v = sh_scores[ei];
            let i_u = ei as u32;
            if v > best_v || (v == best_v && i_u < best_i) {
                best_v = v;
                best_i = i_u;
            }
            ei += cdim;
        }
        sh_bval[tid] = best_v;
        sh_bidx[tid] = best_i;
        sync_cube();

        let mut st = cdim / 2usize;
        while st > 0usize {
            if tid < st {
                let rv = sh_bval[tid + st];
                let lv = sh_bval[tid];
                let ri = sh_bidx[tid + st];
                let li = sh_bidx[tid];
                if rv > lv || (rv == lv && ri < li) {
                    sh_bval[tid] = rv;
                    sh_bidx[tid] = ri;
                }
            }
            sync_cube();
            st /= 2usize;
        }

        if tid == 0usize {
            let chosen_i = sh_bidx[0] as usize;
            sh_pick_i[slot] = sh_bidx[0];
            sh_pick_w[slot] = sh_probs[chosen_i];
            sh_scores[chosen_i] = f32::new(-1.0e30_f32);
        }
        sync_cube();
    }

    if tid == 0usize {
        let mut w_sum = 0.0f32;
        for slot in 0..k_u {
            w_sum += sh_pick_w[slot];
        }
        let scale = if renorm && k_u > 1usize {
            weight_scale / f32::max(w_sum, 1.0e-9_f32)
        } else {
            weight_scale
        };
        for slot in 0..k_u {
            top_idx[slot] = sh_pick_i[slot];
            top_w[slot] = sh_pick_w[slot] * scale;
        }
    }
}

/// Fused `B=1` F32 Router-GEMV + Top-K Softmax selection (`n_experts <= 512`, 1 launch).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_router_gemv_topk_softmax_b1_kernel(
    router_w: &[f32],
    x: &[f32],
    top_idx: &mut [u32],
    top_w: &mut [f32],
    n_experts: u32,
    h: u32,
    k_used: u32,
    weight_scale: f32,
    tail_skip_ratio: f32,
    #[comptime] renorm: bool,
) {
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let n_exp = n_experts as usize;
    let h_u = h as usize;
    let k_u = k_used as usize;

    let mut sh_logits = Shared::<[f32]>::new_slice(MAX_EXPERTS_GPU);
    let mut sh_bval = Shared::<[f32]>::new_slice(256usize);
    let mut sh_bidx = Shared::<[u32]>::new_slice(256usize);
    let mut sh_pick_w = Shared::<[f32]>::new_slice(MAX_TOPK_GPU);
    let mut sh_pick_i = Shared::<[u32]>::new_slice(MAX_TOPK_GPU);

    let mut e = p;
    while e < n_exp {
        let row_off = e * h_u;
        let mut acc = 0.0f32;
        let mut k = lane;
        while k < h_u {
            acc = fma(router_w[row_off + k], x[k], acc);
            k += stride;
        }
        let logit = plane_sum(acc);
        if lane == 0usize {
            sh_logits[e] = logit;
        }
        e += n_planes;
    }
    sync_cube();

    for slot in 0..k_u {
        let mut best_v = f32::new(-1.0e30_f32);
        let mut best_i = 0u32;
        let mut ei = tid;
        while ei < n_exp {
            let v = sh_logits[ei];
            let i_u = ei as u32;
            if v > best_v || (v == best_v && i_u < best_i) {
                best_v = v;
                best_i = i_u;
            }
            ei += cdim;
        }
        sh_bval[tid] = best_v;
        sh_bidx[tid] = best_i;
        sync_cube();

        let mut st = cdim / 2usize;
        while st > 0usize {
            if tid < st {
                let rv = sh_bval[tid + st];
                let lv = sh_bval[tid];
                let ri = sh_bidx[tid + st];
                let li = sh_bidx[tid];
                if rv > lv || (rv == lv && ri < li) {
                    sh_bval[tid] = rv;
                    sh_bidx[tid] = ri;
                }
            }
            sync_cube();
            st /= 2usize;
        }

        if tid == 0usize {
            let chosen_i = sh_bidx[0] as usize;
            sh_pick_i[slot] = sh_bidx[0];
            sh_pick_w[slot] = sh_bval[0];
            sh_logits[chosen_i] = f32::new(-1.0e30_f32);
        }
        sync_cube();
    }

    if tid == 0usize {
        let max_l = sh_pick_w[0];
        let mut exp_sum = 0.0f32;
        for slot in 0..k_u {
            let ev = f32::exp(sh_pick_w[slot] - max_l);
            sh_pick_w[slot] = ev;
            exp_sum += ev;
        }
        let thresh = sh_pick_w[0] * tail_skip_ratio;
        let mut active_sum = 0.0f32;
        for slot in 0..k_u {
            if slot > 0usize && tail_skip_ratio > 0.0f32 && sh_pick_w[slot] < thresh {
                sh_pick_w[slot] = 0.0f32;
            }
            active_sum += sh_pick_w[slot];
        }
        let denom = if renorm {
            f32::max(active_sum, 1.0e-9_f32)
        } else {
            f32::max(exp_sum, 1.0e-9_f32)
        };
        for slot in 0..k_u {
            top_idx[slot] = sh_pick_i[slot];
            top_w[slot] = (sh_pick_w[slot] / denom) * weight_scale;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn moe_router_gemv_topk_sigmoid_bias_b1(
    dev: &UmaDevice,
    router_w_f32: &GpuBuffer,
    x: &GpuBuffer,
    bias: Option<&GpuBuffer>,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    n_experts: usize,
    h: usize,
    k_used: usize,
    renorm: bool,
    weight_scale: f32,
) {
    moe_router_gemv_topk_biased_b1_mode(
        dev,
        router_w_f32,
        x,
        bias,
        top_idx,
        top_w,
        n_experts,
        h,
        k_used,
        renorm,
        weight_scale,
        0,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn moe_router_gemv_topk_sqrtsoftplus_bias_b1(
    dev: &UmaDevice,
    router_w_f32: &GpuBuffer,
    x: &GpuBuffer,
    bias: Option<&GpuBuffer>,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    n_experts: usize,
    h: usize,
    k_used: usize,
    renorm: bool,
    weight_scale: f32,
) {
    moe_router_gemv_topk_biased_b1_mode(
        dev,
        router_w_f32,
        x,
        bias,
        top_idx,
        top_w,
        n_experts,
        h,
        k_used,
        renorm,
        weight_scale,
        1,
    );
}

#[allow(clippy::too_many_arguments)]
fn moe_router_gemv_topk_biased_b1_mode(
    dev: &UmaDevice,
    router_w_f32: &GpuBuffer,
    x: &GpuBuffer,
    bias: Option<&GpuBuffer>,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    n_experts: usize,
    h: usize,
    k_used: usize,
    renorm: bool,
    weight_scale: f32,
    score_mode: u32,
) {
    assert!(n_experts <= MAX_EXPERTS_GPU && k_used <= MAX_TOPK_GPU && k_used <= n_experts);
    let has_bias = bias.is_some();
    let bias_arg = bias.unwrap_or(x);
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        moe_router_gemv_topk_sigmoid_bias_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(cube_dim),
            router_w_f32.as_arg(),
            x.as_arg(),
            bias_arg.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            n_experts as u32,
            h as u32,
            k_used as u32,
            weight_scale,
            has_bias,
            renorm,
            score_mode,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn moe_router_gemv_topk_softmax_b1(
    dev: &UmaDevice,
    router_w_f32: &GpuBuffer,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    n_experts: usize,
    h: usize,
    k_used: usize,
    renorm: bool,
    weight_scale: f32,
    tail_skip_ratio: f32,
) {
    assert!(n_experts <= MAX_EXPERTS_GPU && k_used <= MAX_TOPK_GPU && k_used <= n_experts);
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        moe_router_gemv_topk_softmax_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(cube_dim),
            router_w_f32.as_arg(),
            x.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            n_experts as u32,
            h as u32,
            k_used as u32,
            weight_scale,
            tail_skip_ratio,
            renorm,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn moe_topk_sigmoid_bias(
    dev: &UmaDevice,
    router_logits: &GpuBuffer,
    bias: Option<&GpuBuffer>,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    k_used: usize,
    renorm: bool,
    weight_scale: f32,
) {
    moe_topk_biased_mode(
        dev,
        router_logits,
        bias,
        top_idx,
        top_w,
        batch,
        n_experts,
        k_used,
        renorm,
        weight_scale,
        0,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn moe_topk_sqrtsoftplus_bias(
    dev: &UmaDevice,
    router_logits: &GpuBuffer,
    bias: Option<&GpuBuffer>,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    k_used: usize,
    renorm: bool,
    weight_scale: f32,
) {
    moe_topk_biased_mode(
        dev,
        router_logits,
        bias,
        top_idx,
        top_w,
        batch,
        n_experts,
        k_used,
        renorm,
        weight_scale,
        1,
    );
}

#[allow(clippy::too_many_arguments)]
fn moe_topk_biased_mode(
    dev: &UmaDevice,
    router_logits: &GpuBuffer,
    bias: Option<&GpuBuffer>,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    k_used: usize,
    renorm: bool,
    weight_scale: f32,
    score_mode: u32,
) {
    assert!(
        n_experts <= MAX_EXPERTS_GPU && k_used <= MAX_TOPK_GPU && k_used <= n_experts,
        "moe_topk_biased_mode unsupported shape: n_experts={n_experts}, k_used={k_used}"
    );
    let has_bias = bias.is_some();
    let bias_buf = bias.unwrap_or(router_logits);
    if dev.has_fixed_plane_dim(32) && n_experts <= 256 {
        unsafe {
            moe_topk_sigmoid_bias_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, 1, 1),
                CubeDim::new_1d(32),
                router_logits.as_arg(),
                bias_buf.as_arg(),
                top_idx.as_arg(),
                top_w.as_arg(),
                n_experts as u32,
                k_used as u32,
                weight_scale,
                has_bias,
                renorm,
                score_mode,
            );
        }
        dev.record_launch();
        return;
    }
    unsafe {
        moe_topk_sigmoid_bias_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(256),
            router_logits.as_arg(),
            bias_buf.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            n_experts as u32,
            k_used as u32,
            weight_scale,
            has_bias,
            renorm,
            score_mode,
        );
    }
    dev.record_launch();
}

#[cube]
fn swiglu_oai_val(g: f32, u: f32, alpha: f32, limit: f32) -> f32 {
    let gc = f32::min(g, limit);
    let uc = f32::max(f32::min(u, limit), -limit);
    let glu = gc / (1.0f32 + f32::exp(-gc * alpha));
    (uc + 1.0f32) * glu
}

/// MoE Stage-1 activation helper: `0`=SwiGLU, `1`=SwiGLU-OAI(`alpha`,`limit`), `2`=SiTU(`beta`,`linear_beta`), `3`=SwiGLU-Clamped(`limit`).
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
    } else {
        let gc = f32::min(g, p1);
        let uc = f32::max(f32::min(u, p1), -p1);
        (gc / (1.0f32 + f32::exp(-gc))) * uc
    }
}

#[cube]
fn swiglu_act_val(g: f32, u: f32, alpha: f32, limit: f32, #[comptime] use_oai: bool) -> f32 {
    moe_act_val(g, u, alpha, limit, if use_oai { 1u32 } else { 0u32 })
}

#[cube]
#[inline]
fn smem_tmac_lookup4(sh_lut: &Shared<[f32]>, sh_base: usize, nib: u32) -> f32 {
    let bit0 = nib & 1u32;
    let idx = select(
        bit0 != 0u32,
        (nib >> 1u32) & 7u32,
        ((nib ^ 15u32) >> 1u32) & 7u32,
    ) as usize;
    let val = sh_lut[sh_base + idx * 64usize];
    select(bit0 != 0u32, val, -val)
}

/// Fused Stage 1 for `U3_TMAC_64` MoE: computes `gate` & `up` + `SwiGLU` / `SwiGLU-OAI` for 4 rows per subgroup
/// using bank-conflict-free SMEM 8-entry T-MAC LUT (`4` subgroups per workgroup).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_gate_up_swiglu_oai_u3_tmac_64_kernel(
    gate_bp: &[u32],
    gate_sc: &[u32],
    up_bp: &[u32],
    up_sc: &[u32],
    x_rot: &[f32],
    top_idx: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
    #[comptime] fuse_fwht: bool,
) {
    let n_planes = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let plane_in_cube = PLANE_POS as usize;
    let rq = (CUBE_POS_X as usize) * n_planes + plane_in_cube;
    let slot = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let dff_u = d_ff as usize;
    let row0 = rq * 4usize;

    let mut sh_lut = Shared::<[f32]>::new_slice(8usize * 8usize * 64usize);
    let mut sh_fwht = Shared::<[f32]>::new_slice(32usize);
    let sh_base = plane_in_cube * 512usize + lane;

    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 64usize;

    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut g2 = 0.0f32;
    let mut g3 = 0.0f32;
    let mut u0 = 0.0f32;
    let mut u1 = 0.0f32;
    let mut u2 = 0.0f32;
    let mut u3 = 0.0f32;

    if row0 < dff_u {
        let exp_id = top_idx[t * ku + slot] as usize;
        let bp_base = exp_id * (bp_exp_stride as usize);
        let sc_base = exp_id * (sc_exp_stride as usize);
        let x_base = t * h_u;

        let r0_off = row0 * bpr * 6usize;
        let r1_off = if row0 + 1usize < dff_u {
            (row0 + 1usize) * bpr * 6usize
        } else {
            r0_off
        };
        let r2_off = if row0 + 2usize < dff_u {
            (row0 + 2usize) * bpr * 6usize
        } else {
            r0_off
        };
        let r3_off = if row0 + 3usize < dff_u {
            (row0 + 3usize) * bpr * 6usize
        } else {
            r0_off
        };

        let mut b_idx = lane;
        while b_idx < bpr {
            let g_sp = gate_sc[sc_base + rq * bpr + b_idx];
            let u_sp = up_sc[sc_base + rq * bpr + b_idx];
            let gs0 = unpack_ue5m3(g_sp);
            let gs1 = unpack_ue5m3(g_sp >> 8u32);
            let gs2 = unpack_ue5m3(g_sp >> 16u32);
            let gs3 = unpack_ue5m3(g_sp >> 24u32);
            let us0 = unpack_ue5m3(u_sp);
            let us1 = unpack_ue5m3(u_sp >> 8u32);
            let us2 = unpack_ue5m3(u_sp >> 16u32);
            let us3 = unpack_ue5m3(u_sp >> 24u32);

            let mut dg0 = 0.0f32;
            let mut dg1 = 0.0f32;
            let mut dg2 = 0.0f32;
            let mut dg3 = 0.0f32;
            let mut du0 = 0.0f32;
            let mut du1 = 0.0f32;
            let mut du2 = 0.0f32;
            let mut du3 = 0.0f32;

            for half in 0..2usize {
                let bp_off = b_idx * 6usize + half * 3usize;
                let gb2_0 = gate_bp[bp_base + r0_off + bp_off];
                let gb1_0 = gate_bp[bp_base + r0_off + bp_off + 1usize];
                let gb0_0 = gate_bp[bp_base + r0_off + bp_off + 2usize];
                let gb2_1 = gate_bp[bp_base + r1_off + bp_off];
                let gb1_1 = gate_bp[bp_base + r1_off + bp_off + 1usize];
                let gb0_1 = gate_bp[bp_base + r1_off + bp_off + 2usize];
                let gb2_2 = gate_bp[bp_base + r2_off + bp_off];
                let gb1_2 = gate_bp[bp_base + r2_off + bp_off + 1usize];
                let gb0_2 = gate_bp[bp_base + r2_off + bp_off + 2usize];
                let gb2_3 = gate_bp[bp_base + r3_off + bp_off];
                let gb1_3 = gate_bp[bp_base + r3_off + bp_off + 1usize];
                let gb0_3 = gate_bp[bp_base + r3_off + bp_off + 2usize];

                let ub2_0 = up_bp[bp_base + r0_off + bp_off];
                let ub1_0 = up_bp[bp_base + r0_off + bp_off + 1usize];
                let ub0_0 = up_bp[bp_base + r0_off + bp_off + 2usize];
                let ub2_1 = up_bp[bp_base + r1_off + bp_off];
                let ub1_1 = up_bp[bp_base + r1_off + bp_off + 1usize];
                let ub0_1 = up_bp[bp_base + r1_off + bp_off + 2usize];
                let ub2_2 = up_bp[bp_base + r2_off + bp_off];
                let ub1_2 = up_bp[bp_base + r2_off + bp_off + 1usize];
                let ub0_2 = up_bp[bp_base + r2_off + bp_off + 2usize];
                let ub2_3 = up_bp[bp_base + r3_off + bp_off];
                let ub1_3 = up_bp[bp_base + r3_off + bp_off + 1usize];
                let ub0_3 = up_bp[bp_base + r3_off + bp_off + 2usize];

                let mut lg0_2 = 0.0f32;
                let mut lg0_1 = 0.0f32;
                let mut lg0_0 = 0.0f32;
                let mut lg1_2 = 0.0f32;
                let mut lg1_1 = 0.0f32;
                let mut lg1_0 = 0.0f32;
                let mut lg2_2 = 0.0f32;
                let mut lg2_1 = 0.0f32;
                let mut lg2_0 = 0.0f32;
                let mut lg3_2 = 0.0f32;
                let mut lg3_1 = 0.0f32;
                let mut lg3_0 = 0.0f32;

                let mut lu0_2 = 0.0f32;
                let mut lu0_1 = 0.0f32;
                let mut lu0_0 = 0.0f32;
                let mut lu1_2 = 0.0f32;
                let mut lu1_1 = 0.0f32;
                let mut lu1_0 = 0.0f32;
                let mut lu2_2 = 0.0f32;
                let mut lu2_1 = 0.0f32;
                let mut lu2_0 = 0.0f32;
                let mut lu3_2 = 0.0f32;
                let mut lu3_1 = 0.0f32;
                let mut lu3_0 = 0.0f32;

                for grp in 0..8usize {
                    let k0 = x_base + b_idx * 64usize + half * 32usize + grp * 4usize;
                    let x0 = x_rot[k0];
                    let x1 = x_rot[k0 + 1usize];
                    let x2 = x_rot[k0 + 2usize];
                    let x3 = x_rot[k0 + 3usize];
                    let x0_m1 = x0 - x1;
                    let x0_p1 = x0 + x1;
                    let x2_m3 = -x2 - x3;
                    let x2_p3 = x2 - x3;
                    sh_lut[sh_base] = x0_m1 + x2_m3;
                    sh_lut[sh_base + 64usize] = x0_p1 + x2_m3;
                    sh_lut[sh_base + 128usize] = x0_m1 + x2_p3;
                    sh_lut[sh_base + 192usize] = x0_p1 + x2_p3;
                    sh_lut[sh_base + 256usize] = x0_m1 - x2_p3;
                    sh_lut[sh_base + 320usize] = x0_p1 - x2_p3;
                    sh_lut[sh_base + 384usize] = x0_m1 - x2_m3;
                    sh_lut[sh_base + 448usize] = x0_p1 - x2_m3;

                    let sh = (grp * 4usize) as u32;
                    lg0_2 += smem_tmac_lookup4(&sh_lut, sh_base, (gb2_0 >> sh) & 0xFu32);
                    lg0_1 += smem_tmac_lookup4(&sh_lut, sh_base, (gb1_0 >> sh) & 0xFu32);
                    lg0_0 += smem_tmac_lookup4(&sh_lut, sh_base, (gb0_0 >> sh) & 0xFu32);
                    lg1_2 += smem_tmac_lookup4(&sh_lut, sh_base, (gb2_1 >> sh) & 0xFu32);
                    lg1_1 += smem_tmac_lookup4(&sh_lut, sh_base, (gb1_1 >> sh) & 0xFu32);
                    lg1_0 += smem_tmac_lookup4(&sh_lut, sh_base, (gb0_1 >> sh) & 0xFu32);
                    lg2_2 += smem_tmac_lookup4(&sh_lut, sh_base, (gb2_2 >> sh) & 0xFu32);
                    lg2_1 += smem_tmac_lookup4(&sh_lut, sh_base, (gb1_2 >> sh) & 0xFu32);
                    lg2_0 += smem_tmac_lookup4(&sh_lut, sh_base, (gb0_2 >> sh) & 0xFu32);
                    lg3_2 += smem_tmac_lookup4(&sh_lut, sh_base, (gb2_3 >> sh) & 0xFu32);
                    lg3_1 += smem_tmac_lookup4(&sh_lut, sh_base, (gb1_3 >> sh) & 0xFu32);
                    lg3_0 += smem_tmac_lookup4(&sh_lut, sh_base, (gb0_3 >> sh) & 0xFu32);

                    lu0_2 += smem_tmac_lookup4(&sh_lut, sh_base, (ub2_0 >> sh) & 0xFu32);
                    lu0_1 += smem_tmac_lookup4(&sh_lut, sh_base, (ub1_0 >> sh) & 0xFu32);
                    lu0_0 += smem_tmac_lookup4(&sh_lut, sh_base, (ub0_0 >> sh) & 0xFu32);
                    lu1_2 += smem_tmac_lookup4(&sh_lut, sh_base, (ub2_1 >> sh) & 0xFu32);
                    lu1_1 += smem_tmac_lookup4(&sh_lut, sh_base, (ub1_1 >> sh) & 0xFu32);
                    lu1_0 += smem_tmac_lookup4(&sh_lut, sh_base, (ub0_1 >> sh) & 0xFu32);
                    lu2_2 += smem_tmac_lookup4(&sh_lut, sh_base, (ub2_2 >> sh) & 0xFu32);
                    lu2_1 += smem_tmac_lookup4(&sh_lut, sh_base, (ub1_2 >> sh) & 0xFu32);
                    lu2_0 += smem_tmac_lookup4(&sh_lut, sh_base, (ub0_2 >> sh) & 0xFu32);
                    lu3_2 += smem_tmac_lookup4(&sh_lut, sh_base, (ub2_3 >> sh) & 0xFu32);
                    lu3_1 += smem_tmac_lookup4(&sh_lut, sh_base, (ub1_3 >> sh) & 0xFu32);
                    lu3_0 += smem_tmac_lookup4(&sh_lut, sh_base, (ub0_3 >> sh) & 0xFu32);
                }
                dg0 += 2.0f32 * lg0_2 + lg0_1 + 0.5f32 * lg0_0;
                dg1 += 2.0f32 * lg1_2 + lg1_1 + 0.5f32 * lg1_0;
                dg2 += 2.0f32 * lg2_2 + lg2_1 + 0.5f32 * lg2_0;
                dg3 += 2.0f32 * lg3_2 + lg3_1 + 0.5f32 * lg3_0;

                du0 += 2.0f32 * lu0_2 + lu0_1 + 0.5f32 * lu0_0;
                du1 += 2.0f32 * lu1_2 + lu1_1 + 0.5f32 * lu1_0;
                du2 += 2.0f32 * lu2_2 + lu2_1 + 0.5f32 * lu2_0;
                du3 += 2.0f32 * lu3_2 + lu3_1 + 0.5f32 * lu3_0;
            }

            g0 += gs0 * dg0;
            g1 += gs1 * dg1;
            g2 += gs2 * dg2;
            g3 += gs3 * dg3;
            u0 += us0 * du0;
            u1 += us1 * du1;
            u2 += us2 * du2;
            u3 += us3 * du3;
            b_idx += stride;
        }
    }

    let sg0 = plane_sum(g0);
    let sg1 = plane_sum(g1);
    let sg2 = plane_sum(g2);
    let sg3 = plane_sum(g3);
    let su0 = plane_sum(u0);
    let su1 = plane_sum(u1);
    let su2 = plane_sum(u2);
    let su3 = plane_sum(u3);

    if comptime!(fuse_fwht) {
        if UNIT_POS_PLANE == 0u32 {
            let f_base = plane_in_cube * 4usize;
            sh_fwht[f_base] = if row0 < dff_u {
                moe_act_val(sg0, su0, alpha, limit, act_kind)
            } else {
                0.0f32
            };
            sh_fwht[f_base + 1usize] = if row0 + 1usize < dff_u {
                moe_act_val(sg1, su1, alpha, limit, act_kind)
            } else {
                0.0f32
            };
            sh_fwht[f_base + 2usize] = if row0 + 2usize < dff_u {
                moe_act_val(sg2, su2, alpha, limit, act_kind)
            } else {
                0.0f32
            };
            sh_fwht[f_base + 3usize] = if row0 + 3usize < dff_u {
                moe_act_val(sg3, su3, alpha, limit, act_kind)
            } else {
                0.0f32
            };
        }
        sync_cube();
        if UNIT_POS_X < 32u32 {
            let tid = UNIT_POS_X as usize;
            let out_c = (CUBE_POS_X as usize) * 32usize + tid;
            if out_c < dff_u {
                act_out[(t * ku + slot) * dff_u + out_c] =
                    moe_shuffle_fwht32_lane(sh_fwht[tid], UNIT_POS_X);
            }
        }
    } else if UNIT_POS_PLANE == 0u32 && row0 < dff_u {
        let out_base = (t * ku + slot) * dff_u + row0;
        act_out[out_base] = moe_act_val(sg0, su0, alpha, limit, act_kind);
        if row0 + 1usize < dff_u {
            act_out[out_base + 1usize] = moe_act_val(sg1, su1, alpha, limit, act_kind);
        }
        if row0 + 2usize < dff_u {
            act_out[out_base + 2usize] = moe_act_val(sg2, su2, alpha, limit, act_kind);
        }
        if row0 + 3usize < dff_u {
            act_out[out_base + 3usize] = moe_act_val(sg3, su3, alpha, limit, act_kind);
        }
    }
}

/// Fused Stage 2 for `U3_TMAC_64` MoE: weighted `down` sum across active `k_used` experts + optional shared expert
/// using bank-conflict-free SMEM 8-entry T-MAC LUT (`4` subgroups per workgroup).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_down_weighted_u3_tmac_64_kernel(
    down_bp: &[u32],
    down_sc: &[u32],
    act_rot: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
    #[comptime] has_shared: bool,
) {
    let plane_in_cube = (UNIT_POS_X as usize) / (PLANE_DIM as usize);
    let rq = (CUBE_POS_X as usize) * 4usize + plane_in_cube;
    let t = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let h_u = h as usize;
    let row0 = rq * 4usize;
    if row0 >= h_u {
        terminate!();
    }

    let mut sh_lut = Shared::<[f32]>::new_slice(4usize * 8usize * 64usize);
    let sh_base = plane_in_cube * 512usize + lane;

    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 64usize;

    let r0_off = row0 * bpr * 6usize;
    let r1_off = (row0 + 1usize) * bpr * 6usize;
    let r2_off = (row0 + 2usize) * bpr * 6usize;
    let r3_off = (row0 + 3usize) * bpr * 6usize;

    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;
    let mut total2 = 0.0f32;
    let mut total3 = 0.0f32;

    let total_blocks = ku * bpr;
    let mut idx = lane;
    while idx < total_blocks {
        let slot = idx / bpr;
        let w_exp = top_w[t * ku + slot];
        if w_exp > 0.0f32 {
            let b_idx = idx - slot * bpr;
            let exp_id = top_idx[t * ku + slot] as usize;
            let bp_base = exp_id * (bp_exp_stride as usize);
            let sc_base = exp_id * (sc_exp_stride as usize);
            let a_base = (t * ku + slot) * dff_u;

            let sp = down_sc[sc_base + rq * bpr + b_idx];
            let ws0 = w_exp * unpack_ue5m3(sp);
            let ws1 = w_exp * unpack_ue5m3(sp >> 8u32);
            let ws2 = w_exp * unpack_ue5m3(sp >> 16u32);
            let ws3 = w_exp * unpack_ue5m3(sp >> 24u32);

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;

            for half in 0..2usize {
                let bp_off = b_idx * 6usize + half * 3usize;
                let b2_0 = down_bp[bp_base + r0_off + bp_off];
                let b1_0 = down_bp[bp_base + r0_off + bp_off + 1usize];
                let b0_0 = down_bp[bp_base + r0_off + bp_off + 2usize];
                let b2_1 = down_bp[bp_base + r1_off + bp_off];
                let b1_1 = down_bp[bp_base + r1_off + bp_off + 1usize];
                let b0_1 = down_bp[bp_base + r1_off + bp_off + 2usize];
                let b2_2 = down_bp[bp_base + r2_off + bp_off];
                let b1_2 = down_bp[bp_base + r2_off + bp_off + 1usize];
                let b0_2 = down_bp[bp_base + r2_off + bp_off + 2usize];
                let b2_3 = down_bp[bp_base + r3_off + bp_off];
                let b1_3 = down_bp[bp_base + r3_off + bp_off + 1usize];
                let b0_3 = down_bp[bp_base + r3_off + bp_off + 2usize];

                let mut l0_2 = 0.0f32;
                let mut l0_1 = 0.0f32;
                let mut l0_0 = 0.0f32;
                let mut l1_2 = 0.0f32;
                let mut l1_1 = 0.0f32;
                let mut l1_0 = 0.0f32;
                let mut l2_2 = 0.0f32;
                let mut l2_1 = 0.0f32;
                let mut l2_0 = 0.0f32;
                let mut l3_2 = 0.0f32;
                let mut l3_1 = 0.0f32;
                let mut l3_0 = 0.0f32;

                for grp in 0..8usize {
                    let k0 = a_base + b_idx * 64usize + half * 32usize + grp * 4usize;
                    let x0 = act_rot[k0];
                    let x1 = act_rot[k0 + 1usize];
                    let x2 = act_rot[k0 + 2usize];
                    let x3 = act_rot[k0 + 3usize];
                    let x0_m1 = x0 - x1;
                    let x0_p1 = x0 + x1;
                    let x2_m3 = -x2 - x3;
                    let x2_p3 = x2 - x3;
                    sh_lut[sh_base] = x0_m1 + x2_m3;
                    sh_lut[sh_base + 64usize] = x0_p1 + x2_m3;
                    sh_lut[sh_base + 128usize] = x0_m1 + x2_p3;
                    sh_lut[sh_base + 192usize] = x0_p1 + x2_p3;
                    sh_lut[sh_base + 256usize] = x0_m1 - x2_p3;
                    sh_lut[sh_base + 320usize] = x0_p1 - x2_p3;
                    sh_lut[sh_base + 384usize] = x0_m1 - x2_m3;
                    sh_lut[sh_base + 448usize] = x0_p1 - x2_m3;

                    let sh = (grp * 4usize) as u32;
                    l0_2 += smem_tmac_lookup4(&sh_lut, sh_base, (b2_0 >> sh) & 0xFu32);
                    l0_1 += smem_tmac_lookup4(&sh_lut, sh_base, (b1_0 >> sh) & 0xFu32);
                    l0_0 += smem_tmac_lookup4(&sh_lut, sh_base, (b0_0 >> sh) & 0xFu32);
                    l1_2 += smem_tmac_lookup4(&sh_lut, sh_base, (b2_1 >> sh) & 0xFu32);
                    l1_1 += smem_tmac_lookup4(&sh_lut, sh_base, (b1_1 >> sh) & 0xFu32);
                    l1_0 += smem_tmac_lookup4(&sh_lut, sh_base, (b0_1 >> sh) & 0xFu32);
                    l2_2 += smem_tmac_lookup4(&sh_lut, sh_base, (b2_2 >> sh) & 0xFu32);
                    l2_1 += smem_tmac_lookup4(&sh_lut, sh_base, (b1_2 >> sh) & 0xFu32);
                    l2_0 += smem_tmac_lookup4(&sh_lut, sh_base, (b0_2 >> sh) & 0xFu32);
                    l3_2 += smem_tmac_lookup4(&sh_lut, sh_base, (b2_3 >> sh) & 0xFu32);
                    l3_1 += smem_tmac_lookup4(&sh_lut, sh_base, (b1_3 >> sh) & 0xFu32);
                    l3_0 += smem_tmac_lookup4(&sh_lut, sh_base, (b0_3 >> sh) & 0xFu32);
                }
                d0 += 2.0f32 * l0_2 + l0_1 + 0.5f32 * l0_0;
                d1 += 2.0f32 * l1_2 + l1_1 + 0.5f32 * l1_0;
                d2 += 2.0f32 * l2_2 + l2_1 + 0.5f32 * l2_0;
                d3 += 2.0f32 * l3_2 + l3_1 + 0.5f32 * l3_0;
            }
            total0 += ws0 * d0;
            total1 += ws1 * d1;
            total2 += ws2 * d2;
            total3 += ws3 * d3;
        }
        idx += stride;
    }

    let r0 = plane_sum(total0);
    let r1 = plane_sum(total1);
    let r2 = plane_sum(total2);
    let r3 = plane_sum(total3);
    if UNIT_POS_PLANE == 0u32 {
        let out_off = t * h_u + row0;
        if row0 < h_u {
            out[out_off] = if has_shared {
                r0 + shared_out[out_off]
            } else {
                r0
            };
        }
        if row0 + 1usize < h_u {
            out[out_off + 1usize] = if has_shared {
                r1 + shared_out[out_off + 1usize]
            } else {
                r1
            };
        }
        if row0 + 2usize < h_u {
            out[out_off + 2usize] = if has_shared {
                r2 + shared_out[out_off + 2usize]
            } else {
                r2
            };
        }
        if row0 + 3usize < h_u {
            out[out_off + 3usize] = if has_shared {
                r3 + shared_out[out_off + 3usize]
            } else {
                r3
            };
        }
    }
}

/// Expert-grouped hardware WMMA (`16x16x16` `f16 -> f32`) Stage 1 for `U3_TMAC_64` MoE prefill:
/// `4` waves/WG (`CubeDim = 128`) handle `16` tokens x `64` rows per block tile, dequantizing each
/// active expert's `U3_TMAC_64` weight tile into shared memory ONCE for all 16 tokens in the tile.
/// `tile_meta`: stride `34` `u32`s per tile: `[exp_id, count (1..=16), t0, s0, ..., t15, s15]`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_gate_up_swiglu_oai_u3_tmac_64_wmma_tile16_kernel(
    gate_bp: &[u32],
    gate_sc: &[u32],
    up_bp: &[u32],
    up_sc: &[u32],
    x_rot: &[f32],
    tile_meta: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;
    let tile = CUBE_POS_Y as usize;

    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 64usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 72usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 72usize);
    let mut sh_out_g = Shared::<[f32]>::new_slice(4usize * 256usize);
    let mut sh_out_u = Shared::<[f32]>::new_slice(4usize * 256usize);

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let c_g = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c_u = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let t_loc = tid / 8usize;
    let kx = (tid % 8usize) * 8usize;
    let tx_valid = t_loc < cnt;
    let t_global = if tx_valid {
        tile_meta[tm + 2usize + t_loc * 2usize] as usize
    } else {
        0usize
    };

    let r_loc = tid / 2usize;
    let half = tid % 2usize;
    let g_row = r_base + r_loc;
    let row_valid = g_row < dff_u;
    let rq_idx = g_row / 4usize;
    let r_sub = g_row & 3usize;
    let sc_sh = (r_sub * 8usize) as u32;
    let row_bp_off = if row_valid {
        bp_base + g_row * bpr * 6usize
    } else {
        0usize
    };

    for blk in 0..bpr {
        // Cooperatively load [16 x 64] x_rot tile into sh_x[t_loc, kx..kx+8].
        let sh_x_off = t_loc * 72usize + kx;
        if tx_valid {
            let x_off = t_global * h_u + blk * 64usize + kx;
            #[unroll]
            for j in 0..8usize {
                sh_x[sh_x_off + j] = f16::cast_from(x_rot[x_off + j]);
            }
        } else {
            let z = f16::new(0.0f32);
            #[unroll]
            for j in 0..8usize {
                sh_x[sh_x_off + j] = z;
            }
        }

        // Cooperatively dequantize [64 x 64] gate tile into sh_w.
        if row_valid {
            let s = unpack_ue5m3(gate_sc[sc_base + rq_idx * bpr + blk] >> sc_sh);
            let ho = row_bp_off + blk * 6usize + half * 3usize;
            let mut m2 = gate_bp[ho];
            let mut m1 = gate_bp[ho + 1usize];
            let mut m0 = gate_bp[ho + 2usize];
            let w_off = r_loc * 72usize + half * 32usize;
            for i in 0..32usize {
                let q = ((m2 & 1u32) << 2u32) | ((m1 & 1u32) << 1u32) | (m0 & 1u32);
                sh_w[w_off + i] = f16::cast_from(s * (f32::cast_from(q) - 3.5f32));
                m2 >>= 1u32;
                m1 >>= 1u32;
                m0 >>= 1u32;
            }
        } else {
            let z = f16::new(0.0f32);
            let w_off = r_loc * 72usize + half * 32usize;
            for i in 0..32usize {
                sh_w[w_off + i] = z;
            }
        }
        sync_cube();

        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 72usize), 72u32);
            cmma::load(
                &mut b_mat,
                sh_w.slice((p * 16usize) * 72usize + k_off, 64usize * 72usize),
                72u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_g, &c_g);
        }
        sync_cube();

        // Cooperatively dequantize [64 x 64] up tile into sh_w (reusing sh_x!).
        if row_valid {
            let s = unpack_ue5m3(up_sc[sc_base + rq_idx * bpr + blk] >> sc_sh);
            let ho = row_bp_off + blk * 6usize + half * 3usize;
            let mut m2 = up_bp[ho];
            let mut m1 = up_bp[ho + 1usize];
            let mut m0 = up_bp[ho + 2usize];
            let w_off = r_loc * 72usize + half * 32usize;
            for i in 0..32usize {
                let q = ((m2 & 1u32) << 2u32) | ((m1 & 1u32) << 1u32) | (m0 & 1u32);
                sh_w[w_off + i] = f16::cast_from(s * (f32::cast_from(q) - 3.5f32));
                m2 >>= 1u32;
                m1 >>= 1u32;
                m0 >>= 1u32;
            }
        }
        sync_cube();

        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 72usize), 72u32);
            cmma::load(
                &mut b_mat,
                sh_w.slice((p * 16usize) * 72usize + k_off, 64usize * 72usize),
                72u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_u, &c_u);
        }
        sync_cube();
    }

    cmma::store(
        sh_out_g.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_g,
        16u32,
        MatrixLayout::RowMajor,
    );
    cmma::store(
        sh_out_u.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_u,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();

    let sh_base = p * 256usize;
    let out_row_base = r_base + p * 16usize;
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let lm = idx / 16usize;
        let ln = idx % 16usize;
        let gr = out_row_base + ln;
        if lm < cnt && gr < dff_u {
            let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
                + (tile_meta[tm + 3usize + lm * 2usize] as usize);
            let gv = sh_out_g[sh_base + idx];
            let uv = sh_out_u[sh_base + idx];
            act_out[sl * dff_u + gr] = swiglu_oai_val(gv, uv, alpha, limit);
        }
    }
}

/// Expert-grouped hardware WMMA (`16x16x16` `f16 -> f32`) Stage 2 for `U3_TMAC_64` MoE prefill:
/// writes each slot's unweighted `down(act_rot)` to `slot_out[slot * h + row]` (zero atomics).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_down_u3_tmac_64_wmma_tile16_kernel(
    down_bp: &[u32],
    down_sc: &[u32],
    act_rot: &[f32],
    tile_meta: &[u32],
    slot_out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;
    let tile = CUBE_POS_Y as usize;

    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 64usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 72usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 72usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let c_mat = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let t_loc = tid / 8usize;
    let kx = (tid % 8usize) * 8usize;
    let tx_valid = t_loc < cnt;
    let slot_global = if tx_valid {
        (tile_meta[tm + 2usize + t_loc * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + t_loc * 2usize] as usize)
    } else {
        0usize
    };

    let r_loc = tid / 2usize;
    let half = tid % 2usize;
    let g_row = r_base + r_loc;
    let row_valid = g_row < h_u;
    let rq_idx = g_row / 4usize;
    let r_sub = g_row & 3usize;
    let sc_sh = (r_sub * 8usize) as u32;
    let row_bp_off = if row_valid {
        bp_base + g_row * bpr * 6usize
    } else {
        0usize
    };

    for blk in 0..bpr {
        let sh_x_off = t_loc * 72usize + kx;
        if tx_valid {
            let x_off = slot_global * dff_u + blk * 64usize + kx;
            #[unroll]
            for j in 0..8usize {
                sh_x[sh_x_off + j] = f16::cast_from(act_rot[x_off + j]);
            }
        } else {
            let z = f16::new(0.0f32);
            #[unroll]
            for j in 0..8usize {
                sh_x[sh_x_off + j] = z;
            }
        }

        if row_valid {
            let s = unpack_ue5m3(down_sc[sc_base + rq_idx * bpr + blk] >> sc_sh);
            let ho = row_bp_off + blk * 6usize + half * 3usize;
            let mut m2 = down_bp[ho];
            let mut m1 = down_bp[ho + 1usize];
            let mut m0 = down_bp[ho + 2usize];
            let w_off = r_loc * 72usize + half * 32usize;
            for i in 0..32usize {
                let q = ((m2 & 1u32) << 2u32) | ((m1 & 1u32) << 1u32) | (m0 & 1u32);
                sh_w[w_off + i] = f16::cast_from(s * (f32::cast_from(q) - 3.5f32));
                m2 >>= 1u32;
                m1 >>= 1u32;
                m0 >>= 1u32;
            }
        } else {
            let z = f16::new(0.0f32);
            let w_off = r_loc * 72usize + half * 32usize;
            for i in 0..32usize {
                sh_w[w_off + i] = z;
            }
        }
        sync_cube();

        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 72usize), 72u32);
            cmma::load(
                &mut b_mat,
                sh_w.slice((p * 16usize) * 72usize + k_off, 64usize * 72usize),
                72u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
        }
        sync_cube();
    }

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();

    let sh_base = p * 256usize;
    let out_row_base = r_base + p * 16usize;
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let lm = idx / 16usize;
        let ln = idx % 16usize;
        let gr = out_row_base + ln;
        if lm < cnt && gr < h_u {
            let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
                + (tile_meta[tm + 3usize + lm * 2usize] as usize);
            slot_out[sl * h_u + gr] = sh_out[sh_base + idx];
        }
    }
}

#[cube(launch_unchecked)]
fn moe_reduce_slots_with_shared_kernel(
    slot_out: &[f32],
    top_w: &[f32],
    shared_out: &[f32],
    out: &mut [f32],
    h: u32,
    k_used: u32,
    #[comptime] has_shared: bool,
) {
    let col = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let t = CUBE_POS_Y as usize;
    let h_u = h as usize;
    if col >= h_u {
        terminate!();
    }
    let ku = k_used as usize;
    let mut sum = 0.0f32;
    if has_shared {
        sum = shared_out[t * h_u + col];
    }
    for s in 0..ku {
        let idx = t * ku + s;
        sum += top_w[idx] * slot_out[idx * h_u + col];
    }
    out[t * h_u + col] = sum;
}

#[cube(launch_unchecked)]
fn moe_reduce_slots_with_shared_vec4_kernel(
    slot_out: &[Vector<f32, Const<4>>],
    top_w: &[f32],
    shared_out: &[Vector<f32, Const<4>>],
    out: &mut [Vector<f32, Const<4>>],
    h_vec4: u32,
    k_used: u32,
    #[comptime] has_shared: bool,
) {
    let col = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let t = CUBE_POS_Y as usize;
    let h4 = h_vec4 as usize;
    if col >= h4 {
        terminate!();
    }
    let ku = k_used as usize;
    let mut sum = if has_shared {
        shared_out[t * h4 + col]
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };
    for s in 0..ku {
        let idx = t * ku + s;
        sum = fma(slot_out[idx * h4 + col], Vector::new(top_w[idx]), sum);
    }
    out[t * h4 + col] = sum;
}

#[allow(clippy::too_many_arguments)]
fn launch_moe_reduce_slots_with_shared(
    dev: &UmaDevice,
    slot_out: &GpuBuffer,
    top_w: &GpuBuffer,
    sh_buf: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    k_used: usize,
    has_shared: bool,
) {
    if h.is_multiple_of(4)
        && slot_out.len.is_multiple_of(4)
        && (!has_shared || sh_buf.len.is_multiple_of(4))
        && out.len.is_multiple_of(4)
    {
        let h4 = h / 4;
        unsafe {
            moe_reduce_slots_with_shared_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h4.div_ceil(256) as u32, batch as u32, 1),
                CubeDim::new_1d(256),
                slot_out.as_vec4_arg(),
                top_w.as_arg(),
                sh_buf.as_vec4_arg(),
                out.as_vec4_arg(),
                h4 as u32,
                k_used as u32,
                has_shared,
            );
        }
    } else {
        unsafe {
            moe_reduce_slots_with_shared_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h.div_ceil(256) as u32, batch as u32, 1),
                CubeDim::new_1d(256),
                slot_out.as_arg(),
                top_w.as_arg(),
                sh_buf.as_arg(),
                out.as_arg(),
                h as u32,
                k_used as u32,
                has_shared,
            );
        }
    }
    dev.record_launch();
}

#[cube]
fn dequant_u3_tmac_64_row32_lut(
    bp: &[u32],
    sc: &[u32],
    sh_w: &mut Shared<[f16]>,
    sh_lut: &Shared<[Vector<f16, Const<4>>]>,
    row_valid: bool,
    row_bp_base: usize,
    row_sc_base: usize,
    sc_sh: u32,
    bpr: usize,
    blk_idx: usize,
    w_half: usize,
    w_off: usize,
    two_h: Vector<f16, Const<4>>,
    four_h: Vector<f16, Const<4>>,
) {
    if row_valid {
        let s = unpack_ue5m3(sc[row_sc_base + blk_idx] >> sc_sh);
        let s_v = Vector::<f16, Const<4>>::new(f16::cast_from(s));
        let ho = row_bp_base + blk_idx * 6usize + w_half * 3usize;
        let m2 = bp[ho];
        let m1 = bp[ho + 1usize];
        let m0 = bp[ho + 2usize];
        #[unroll]
        for g in 0..8usize {
            let sh = (g * 4usize) as u32;
            let v2 = sh_lut[((m2 >> sh) & 0xFu32) as usize];
            let v1 = sh_lut[((m1 >> sh) & 0xFu32) as usize];
            let v0 = sh_lut[((m0 >> sh) & 0xFu32) as usize];
            let w4 = fma(v2, four_h, fma(v1, two_h, v0)) * s_v;
            let wo = w_off + g * 4usize;
            sh_w[wo] = w4.extract(0usize);
            sh_w[wo + 1usize] = w4.extract(1usize);
            sh_w[wo + 2usize] = w4.extract(2usize);
            sh_w[wo + 3usize] = w4.extract(3usize);
        }
    } else {
        let z = f16::new(0.0f32);
        #[unroll]
        for i in 0..32usize {
            sh_w[w_off + i] = z;
        }
    }
    let _ = bpr;
}

#[cube]
fn dequant_u2_tmac_row32_lut(
    bp: &[u32],
    sc: &[u32],
    sh_w: &mut Shared<[f16]>,
    sh_sgn_lut: &Shared<[Vector<f16, Const<4>>]>,
    sh_mag_lut: &Shared<[Vector<f16, Const<4>>]>,
    row_valid: bool,
    row_bp_base: usize,
    row_sc_base: usize,
    sc_sh: u32,
    blk_idx: usize,
    w_off: usize,
) {
    if row_valid {
        let s = unpack_ue5m3(sc[row_sc_base + blk_idx] >> sc_sh);
        let s_v = Vector::<f16, Const<4>>::new(f16::cast_from(s));
        let ho = row_bp_base + blk_idx * 2usize;
        let sgn = bp[ho];
        let mag = bp[ho + 1usize];
        #[unroll]
        for g in 0..8usize {
            let sh = (g * 4usize) as u32;
            let vs = sh_sgn_lut[((sgn >> sh) & 0xFu32) as usize];
            let vm = sh_mag_lut[((mag >> sh) & 0xFu32) as usize];
            let w4 = vs * vm * s_v;
            let wo = w_off + g * 4usize;
            sh_w[wo] = w4.extract(0usize);
            sh_w[wo + 1usize] = w4.extract(1usize);
            sh_w[wo + 2usize] = w4.extract(2usize);
            sh_w[wo + 3usize] = w4.extract(3usize);
        }
    } else {
        let z = f16::new(0.0f32);
        #[unroll]
        for i in 0..32usize {
            sh_w[w_off + i] = z;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[cube]
fn wmma_stage1_tile16_epilogue(
    tile_meta: &[u32],
    sh_out: &mut Shared<[f32]>,
    act_out: &mut [f32],
    tm: usize,
    r_base: usize,
    cnt: usize,
    dff_u: usize,
    ku: usize,
    p: usize,
    lane: usize,
    k_grp: usize,
    wn: usize,
    p_lo: usize,
    p_hi: usize,
    g0: f32,
    g1: f32,
    g2: f32,
    g3: f32,
    g4: f32,
    g5: f32,
    g6: f32,
    g7: f32,
    alpha: f32,
    limit: f32,
    #[comptime] fuse_fwht: bool,
    #[comptime] act_kind: u32,
) {
    if fuse_fwht {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut s4 = 0.0f32;
        let mut s5 = 0.0f32;
        let mut s6 = 0.0f32;
        let mut s7 = 0.0f32;
        if k_grp == 0usize {
            s0 = moe_act_val(
                g0,
                sh_out[p_lo + lane] + sh_out[p_hi + lane],
                alpha,
                limit,
                act_kind,
            );
            s1 = moe_act_val(
                g1,
                sh_out[p_lo + lane + 32usize] + sh_out[p_hi + lane + 32usize],
                alpha,
                limit,
                act_kind,
            );
            s2 = moe_act_val(
                g2,
                sh_out[p_lo + lane + 64usize] + sh_out[p_hi + lane + 64usize],
                alpha,
                limit,
                act_kind,
            );
            s3 = moe_act_val(
                g3,
                sh_out[p_lo + lane + 96usize] + sh_out[p_hi + lane + 96usize],
                alpha,
                limit,
                act_kind,
            );
            s4 = moe_act_val(
                g4,
                sh_out[p_lo + lane + 128usize] + sh_out[p_hi + lane + 128usize],
                alpha,
                limit,
                act_kind,
            );
            s5 = moe_act_val(
                g5,
                sh_out[p_lo + lane + 160usize] + sh_out[p_hi + lane + 160usize],
                alpha,
                limit,
                act_kind,
            );
            s6 = moe_act_val(
                g6,
                sh_out[p_lo + lane + 192usize] + sh_out[p_hi + lane + 192usize],
                alpha,
                limit,
                act_kind,
            );
            s7 = moe_act_val(
                g7,
                sh_out[p_lo + lane + 224usize] + sh_out[p_hi + lane + 224usize],
                alpha,
                limit,
                act_kind,
            );
        }
        sync_cube();
        if k_grp == 0usize {
            let wn16 = wn * 16usize;
            let idx0 = lane;
            sh_out[(idx0 / 16usize) * 64usize + wn16 + (idx0 % 16usize)] = s0;
            let idx1 = lane + 32usize;
            sh_out[(idx1 / 16usize) * 64usize + wn16 + (idx1 % 16usize)] = s1;
            let idx2 = lane + 64usize;
            sh_out[(idx2 / 16usize) * 64usize + wn16 + (idx2 % 16usize)] = s2;
            let idx3 = lane + 96usize;
            sh_out[(idx3 / 16usize) * 64usize + wn16 + (idx3 % 16usize)] = s3;
            let idx4 = lane + 128usize;
            sh_out[(idx4 / 16usize) * 64usize + wn16 + (idx4 % 16usize)] = s4;
            let idx5 = lane + 160usize;
            sh_out[(idx5 / 16usize) * 64usize + wn16 + (idx5 % 16usize)] = s5;
            let idx6 = lane + 192usize;
            sh_out[(idx6 / 16usize) * 64usize + wn16 + (idx6 % 16usize)] = s6;
            let idx7 = lane + 224usize;
            sh_out[(idx7 / 16usize) * 64usize + wn16 + (idx7 % 16usize)] = s7;
        }
        sync_cube();

        let blk32 = p % 2usize;
        let m_grp = p / 2usize;
        let out_col = r_base + blk32 * 32usize + lane;
        let col_ok = out_col < dff_u;
        let lane_u32 = lane as u32;
        #[unroll]
        for pass in 0..4usize {
            let lm = pass * 4usize + m_grp;
            if lm < cnt {
                let v = sh_out[lm * 64usize + blk32 * 32usize + lane];
                let rv = moe_shuffle_fwht32_lane(v, lane_u32);
                if col_ok {
                    let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
                        + (tile_meta[tm + 3usize + lm * 2usize] as usize);
                    act_out[sl * dff_u + out_col] = rv;
                }
            }
        }
    } else if k_grp == 0usize {
        let out_row_base = r_base + wn * 16usize;
        write_swiglu_splitk_elem(
            tile_meta,
            sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            0usize,
            g0,
            alpha,
            limit,
            act_kind,
        );
        write_swiglu_splitk_elem(
            tile_meta,
            sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            1usize,
            g1,
            alpha,
            limit,
            act_kind,
        );
        write_swiglu_splitk_elem(
            tile_meta,
            sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            2usize,
            g2,
            alpha,
            limit,
            act_kind,
        );
        write_swiglu_splitk_elem(
            tile_meta,
            sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            3usize,
            g3,
            alpha,
            limit,
            act_kind,
        );
        write_swiglu_splitk_elem(
            tile_meta,
            sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            4usize,
            g4,
            alpha,
            limit,
            act_kind,
        );
        write_swiglu_splitk_elem(
            tile_meta,
            sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            5usize,
            g5,
            alpha,
            limit,
            act_kind,
        );
        write_swiglu_splitk_elem(
            tile_meta,
            sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            6usize,
            g6,
            alpha,
            limit,
            act_kind,
        );
        write_swiglu_splitk_elem(
            tile_meta,
            sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            7usize,
            g7,
            alpha,
            limit,
            act_kind,
        );
    }
}

#[cube]
fn dequant_uprog24_row32(
    plane_hi: &[u32],
    plane_lo: &[u32],
    sc: &[u32],
    sh_w: &mut Shared<[f16]>,
    row_valid: bool,
    row_bp_base: usize,
    row_sc_base: usize,
    sc_sh: u32,
    blk_idx: usize,
    w_off: usize,
) {
    if row_valid {
        let s = unpack_ue5m3(sc[row_sc_base + blk_idx] >> sc_sh);
        let ho = row_bp_base + blk_idx * 2usize;
        #[unroll]
        for half in 0..2usize {
            let hi = plane_hi[ho + half];
            let lo = plane_lo[ho + half];
            #[unroll]
            for i in 0..16usize {
                let sh = (i * 2usize) as u32;
                let q4 = (((hi >> sh) & 3u32) << 2u32) | ((lo >> sh) & 3u32);
                sh_w[w_off + half * 16usize + i] =
                    f16::cast_from(s * (f32::cast_from(q4) - 7.5f32));
            }
        }
    } else {
        let z = f16::new(0.0f32);
        #[unroll]
        for i in 0..32usize {
            sh_w[w_off + i] = z;
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn write_uprog24_swiglu_splitk_elem(
    tile_meta: &[u32],
    sh_out: &Shared<[f32]>,
    act_out: &mut [f32],
    tm: usize,
    p_lo: usize,
    p_hi: usize,
    out_row_base: usize,
    cnt: usize,
    dff_u: usize,
    ku: usize,
    lane: usize,
    e: usize,
    gv: f32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
) {
    let idx = lane + e * 32usize;
    let lm = idx / 16usize;
    let gr = out_row_base + (idx % 16usize);
    if lm < cnt && gr < dff_u {
        let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + lm * 2usize] as usize);
        let uv = sh_out[p_lo + idx] + sh_out[p_hi + idx];
        act_out[sl * dff_u + gr] = moe_act_val(gv, uv, alpha, limit, act_kind);
    }
}

/// 16-wave/CU (`29,312 B` LDS -> 2 WGs/CU) `M16 x N64 x K128` Split-K2 hardware WMMA Stage 1 for `U_PROG24` MoE.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_gate_up_uprog24_wmma_tile16_k128_w256_kernel(
    gate_hi: &[u32],
    gate_lo: &[u32],
    gate_sc: &[u32],
    up_hi: &[u32],
    up_lo: &[u32],
    up_sc: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    tile_count: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
    #[comptime] fuse_fwht: bool,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let k_grp = p / 4usize;
    let wn = p % 4usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;

    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 32usize;
    let vec4_k = h_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 132usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 132usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 256usize);

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let c_g = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c_u = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let xt_in = tid / 32usize;
    let xk_v = tid % 32usize;
    let tx_v0 = xt_in < cnt;
    let x_row0 = if tx_v0 {
        (tile_meta[tm + 2usize + xt_in * 2usize] as usize) * vec4_k
    } else {
        0usize
    };
    let tx_v1 = (xt_in + 8usize) < cnt;
    let x_row1 = if tx_v1 {
        (tile_meta[tm + 2usize + (xt_in + 8usize) * 2usize] as usize) * vec4_k
    } else {
        0usize
    };
    let sh_x0 = xt_in * 132usize + xk_v * 4usize;
    let sh_x1 = (xt_in + 8usize) * 132usize + xk_v * 4usize;

    let wr_in = tid / 4usize;
    let w_kh = tid % 4usize;
    let g_row = r_base + wr_in;
    let row_valid = g_row < dff_u;
    let rq_idx = g_row / 4usize;
    let sc_sh = ((g_row & 3usize) * 8usize) as u32;
    let row_bp_base = if row_valid {
        bp_base + g_row * bpr * 2usize
    } else {
        0usize
    };
    let row_sc_base = if row_valid {
        sc_base + rq_idx * bpr
    } else {
        0usize
    };
    let w_off = wr_in * 132usize + w_kh * 32usize;
    let k_base_sub = k_grp * 64usize;
    let w_n_base = (wn * 16usize) * 132usize;

    if !tx_v0 {
        let z = f16::new(0.0f32);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x0 + c] = z;
        }
    }
    if !tx_v1 {
        let z = f16::new(0.0f32);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x1 + c] = z;
        }
    }

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_v_base = (blk_base / 2usize) * 16usize + xk_v;
        if tx_v0 {
            let xv = x_rot[x_row0 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x0 + c] = f16::cast_from(xv.extract(c));
            }
        }
        if tx_v1 {
            let xv = x_rot[x_row1 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x1 + c] = f16::cast_from(xv.extract(c));
            }
        }

        let blk_idx = blk_base + w_kh;
        dequant_uprog24_row32(
            gate_hi,
            gate_lo,
            gate_sc,
            &mut sh_w,
            row_valid,
            row_bp_base,
            row_sc_base,
            sc_sh,
            blk_idx,
            w_off,
        );
        sync_cube();

        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_base_sub + k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 132usize), 132u32);
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, 64usize * 132usize),
                132u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_g, &c_g);
        }
        sync_cube();

        dequant_uprog24_row32(
            up_hi,
            up_lo,
            up_sc,
            &mut sh_w,
            row_valid,
            row_bp_base,
            row_sc_base,
            sc_sh,
            blk_idx,
            w_off,
        );
        sync_cube();

        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_base_sub + k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 132usize), 132u32);
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, 64usize * 132usize),
                132u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_u, &c_u);
        }
        sync_cube();

        blk_base += 4usize;
    }

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_g,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();
    let p_lo = p * 256usize;
    let p_hi = (p + 4usize) * 256usize;
    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut g2 = 0.0f32;
    let mut g3 = 0.0f32;
    let mut g4 = 0.0f32;
    let mut g5 = 0.0f32;
    let mut g6 = 0.0f32;
    let mut g7 = 0.0f32;
    if k_grp == 0usize {
        g0 = sh_out[p_lo + lane] + sh_out[p_hi + lane];
        g1 = sh_out[p_lo + lane + 32usize] + sh_out[p_hi + lane + 32usize];
        g2 = sh_out[p_lo + lane + 64usize] + sh_out[p_hi + lane + 64usize];
        g3 = sh_out[p_lo + lane + 96usize] + sh_out[p_hi + lane + 96usize];
        g4 = sh_out[p_lo + lane + 128usize] + sh_out[p_hi + lane + 128usize];
        g5 = sh_out[p_lo + lane + 160usize] + sh_out[p_hi + lane + 160usize];
        g6 = sh_out[p_lo + lane + 192usize] + sh_out[p_hi + lane + 192usize];
        g7 = sh_out[p_lo + lane + 224usize] + sh_out[p_hi + lane + 224usize];
    }
    sync_cube();

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_u,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();

    if fuse_fwht {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut s4 = 0.0f32;
        let mut s5 = 0.0f32;
        let mut s6 = 0.0f32;
        let mut s7 = 0.0f32;
        if k_grp == 0usize {
            s0 = moe_act_val(
                g0,
                sh_out[p_lo + lane] + sh_out[p_hi + lane],
                alpha,
                limit,
                act_kind,
            );
            s1 = moe_act_val(
                g1,
                sh_out[p_lo + lane + 32usize] + sh_out[p_hi + lane + 32usize],
                alpha,
                limit,
                act_kind,
            );
            s2 = moe_act_val(
                g2,
                sh_out[p_lo + lane + 64usize] + sh_out[p_hi + lane + 64usize],
                alpha,
                limit,
                act_kind,
            );
            s3 = moe_act_val(
                g3,
                sh_out[p_lo + lane + 96usize] + sh_out[p_hi + lane + 96usize],
                alpha,
                limit,
                act_kind,
            );
            s4 = moe_act_val(
                g4,
                sh_out[p_lo + lane + 128usize] + sh_out[p_hi + lane + 128usize],
                alpha,
                limit,
                act_kind,
            );
            s5 = moe_act_val(
                g5,
                sh_out[p_lo + lane + 160usize] + sh_out[p_hi + lane + 160usize],
                alpha,
                limit,
                act_kind,
            );
            s6 = moe_act_val(
                g6,
                sh_out[p_lo + lane + 192usize] + sh_out[p_hi + lane + 192usize],
                alpha,
                limit,
                act_kind,
            );
            s7 = moe_act_val(
                g7,
                sh_out[p_lo + lane + 224usize] + sh_out[p_hi + lane + 224usize],
                alpha,
                limit,
                act_kind,
            );
        }
        sync_cube();
        if k_grp == 0usize {
            let wn16 = wn * 16usize;
            let idx0 = lane;
            sh_out[(idx0 / 16usize) * 64usize + wn16 + (idx0 % 16usize)] = s0;
            let idx1 = lane + 32usize;
            sh_out[(idx1 / 16usize) * 64usize + wn16 + (idx1 % 16usize)] = s1;
            let idx2 = lane + 64usize;
            sh_out[(idx2 / 16usize) * 64usize + wn16 + (idx2 % 16usize)] = s2;
            let idx3 = lane + 96usize;
            sh_out[(idx3 / 16usize) * 64usize + wn16 + (idx3 % 16usize)] = s3;
            let idx4 = lane + 128usize;
            sh_out[(idx4 / 16usize) * 64usize + wn16 + (idx4 % 16usize)] = s4;
            let idx5 = lane + 160usize;
            sh_out[(idx5 / 16usize) * 64usize + wn16 + (idx5 % 16usize)] = s5;
            let idx6 = lane + 192usize;
            sh_out[(idx6 / 16usize) * 64usize + wn16 + (idx6 % 16usize)] = s6;
            let idx7 = lane + 224usize;
            sh_out[(idx7 / 16usize) * 64usize + wn16 + (idx7 % 16usize)] = s7;
        }
        sync_cube();

        let blk32 = p % 2usize;
        let m_grp = p / 2usize;
        let out_col = r_base + blk32 * 32usize + lane;
        let col_ok = out_col < dff_u;
        let lane_u32 = lane as u32;
        #[unroll]
        for pass in 0..4usize {
            let lm = pass * 4usize + m_grp;
            if lm < cnt {
                let v = sh_out[lm * 64usize + blk32 * 32usize + lane];
                let rv = moe_shuffle_fwht32_lane(v, lane_u32);
                if col_ok {
                    let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
                        + (tile_meta[tm + 3usize + lm * 2usize] as usize);
                    act_out[sl * dff_u + out_col] = rv;
                }
            }
        }
    } else if k_grp == 0usize {
        let out_row_base = r_base + wn * 16usize;
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            0usize,
            g0,
            alpha,
            limit,
            act_kind,
        );
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            1usize,
            g1,
            alpha,
            limit,
            act_kind,
        );
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            2usize,
            g2,
            alpha,
            limit,
            act_kind,
        );
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            3usize,
            g3,
            alpha,
            limit,
            act_kind,
        );
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            4usize,
            g4,
            alpha,
            limit,
            act_kind,
        );
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            5usize,
            g5,
            alpha,
            limit,
            act_kind,
        );
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            6usize,
            g6,
            alpha,
            limit,
            act_kind,
        );
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            7usize,
            g7,
            alpha,
            limit,
            act_kind,
        );
    }
}

/// 16-wave/CU (`29,312 B` LDS -> 2 WGs/CU) `M16 x N64 x K128` Split-K2 hardware WMMA Stage 2 for `U_PROG24` MoE.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_down_uprog24_wmma_tile16_k128_w256_kernel(
    down_hi: &[u32],
    down_lo: &[u32],
    down_sc: &[u32],
    act_rot: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    tile_count: &[u32],
    slot_out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let k_grp = p / 4usize;
    let wn = p % 4usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;

    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 32usize;
    let vec4_k = dff_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 132usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 132usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 256usize);

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let c_mat = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let xt_in = tid / 32usize;
    let xk_v = tid % 32usize;
    let tx_v0 = xt_in < cnt;
    let sl_0 = if tx_v0 {
        ((tile_meta[tm + 2usize + xt_in * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + xt_in * 2usize] as usize))
            * vec4_k
    } else {
        0usize
    };
    let tx_v1 = (xt_in + 8usize) < cnt;
    let sl_1 = if tx_v1 {
        ((tile_meta[tm + 2usize + (xt_in + 8usize) * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + (xt_in + 8usize) * 2usize] as usize))
            * vec4_k
    } else {
        0usize
    };
    let sh_x0 = xt_in * 132usize + xk_v * 4usize;
    let sh_x1 = (xt_in + 8usize) * 132usize + xk_v * 4usize;

    let wr_in = tid / 4usize;
    let w_kh = tid % 4usize;
    let g_row = r_base + wr_in;
    let row_valid = g_row < h_u;
    let rq_idx = g_row / 4usize;
    let sc_sh = ((g_row & 3usize) * 8usize) as u32;
    let row_bp_base = if row_valid {
        bp_base + g_row * bpr * 2usize
    } else {
        0usize
    };
    let row_sc_base = if row_valid {
        sc_base + rq_idx * bpr
    } else {
        0usize
    };
    let w_off = wr_in * 132usize + w_kh * 32usize;
    let k_base_sub = k_grp * 64usize;
    let w_n_base = (wn * 16usize) * 132usize;

    if !tx_v0 {
        let z = f16::new(0.0f32);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x0 + c] = z;
        }
    }
    if !tx_v1 {
        let z = f16::new(0.0f32);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x1 + c] = z;
        }
    }

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_v_base = (blk_base / 2usize) * 16usize + xk_v;
        if tx_v0 {
            let xv = act_rot[sl_0 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x0 + c] = f16::cast_from(xv.extract(c));
            }
        }
        if tx_v1 {
            let xv = act_rot[sl_1 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x1 + c] = f16::cast_from(xv.extract(c));
            }
        }

        let blk_idx = blk_base + w_kh;
        dequant_uprog24_row32(
            down_hi,
            down_lo,
            down_sc,
            &mut sh_w,
            row_valid,
            row_bp_base,
            row_sc_base,
            sc_sh,
            blk_idx,
            w_off,
        );
        sync_cube();

        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_base_sub + k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 132usize), 132u32);
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, 64usize * 132usize),
                132u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
        }
        sync_cube();

        blk_base += 4usize;
    }

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();

    if k_grp == 0usize {
        let p_lo = p * 256usize;
        let p_hi = (p + 4usize) * 256usize;
        let out_row_base = r_base + wn * 16usize;
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let lm = idx / 16usize;
            let gr = out_row_base + (idx % 16usize);
            if lm < cnt && gr < h_u {
                let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
                    + (tile_meta[tm + 3usize + lm * 2usize] as usize);
                slot_out[sl * h_u + gr] = sh_out[p_lo + idx] + sh_out[p_hi + idx];
            }
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn write_swiglu_tile_elem(
    tile_meta: &[u32],
    sh_out: &Shared<[f32]>,
    act_out: &mut [f32],
    tm: usize,
    sh_base: usize,
    m_off: usize,
    out_row_base: usize,
    cnt: usize,
    dff_u: usize,
    ku: usize,
    lane: usize,
    e: usize,
    gv: f32,
    alpha: f32,
    limit: f32,
) {
    let idx = lane + e * 32usize;
    let lm = m_off + (idx / 16usize);
    let gr = out_row_base + (idx % 16usize);
    if lm < cnt && gr < dff_u {
        let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + lm * 2usize] as usize);
        act_out[sl * dff_u + gr] = swiglu_oai_val(gv, sh_out[sh_base + idx], alpha, limit);
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn write_swiglu_splitk_elem(
    tile_meta: &[u32],
    sh_out: &mut Shared<[f32]>,
    act_out: &mut [f32],
    tm: usize,
    p_lo: usize,
    p_hi: usize,
    out_row_base: usize,
    cnt: usize,
    dff_u: usize,
    ku: usize,
    lane: usize,
    e: usize,
    gv: f32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
) {
    let idx = lane + e * 32usize;
    let lm = idx / 16usize;
    let gr = out_row_base + (idx % 16usize);
    if lm < cnt && gr < dff_u {
        let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + lm * 2usize] as usize);
        let uv = sh_out[p_lo + idx] + sh_out[p_hi + idx];
        act_out[sl * dff_u + gr] = moe_act_val(gv, uv, alpha, limit, act_kind);
    }
}

/// Builds up to 16-slot expert tile metadata directly on GPU (`CubeDim=256`, 1 WG, up to 512 experts)
/// via LDS `sh_top` (`n_slots <= 6144`).
#[cube(launch_unchecked)]
#[allow(clippy::manual_div_ceil)]
fn moe_build_tiles16_gpu_kernel(
    top_idx: &[u32],
    tile_meta: &mut [u32],
    tile_count: &mut [u32],
    n_slots: u32,
    k_used: u32,
) {
    let tid = UNIT_POS_X as usize;
    let ns = n_slots as usize;
    let ku = k_used as usize;
    let e0 = tid;
    let e1 = tid + 256usize;
    let e0_u = e0 as u32;
    let e1_u = e1 as u32;

    let mut sh_top = Shared::<[u32]>::new_slice(6144usize);
    let mut sh_cnt = Shared::<[u32]>::new_slice(512usize);
    let mut sh_off = Shared::<[u32]>::new_slice(512usize);

    let mut li = tid;
    while li < ns {
        sh_top[li] = top_idx[li];
        li += 256usize;
    }
    sync_cube();

    let mut cnt0 = 0usize;
    let mut cnt1 = 0usize;
    for i in 0..ns {
        let ex = sh_top[i];
        if ex == e0_u {
            cnt0 += 1usize;
        } else if ex == e1_u {
            cnt1 += 1usize;
        }
    }
    sh_cnt[e0] = ((cnt0 + 15usize) / 16usize) as u32;
    sh_cnt[e1] = ((cnt1 + 15usize) / 16usize) as u32;
    sync_cube();

    if tid == 0usize {
        let mut acc = 0u32;
        for e in 0..512usize {
            sh_off[e] = acc;
            acc += sh_cnt[e];
        }
        tile_count[0] = acc;
    }
    sync_cube();

    if cnt0 > 0usize {
        let base_tile = sh_off[e0] as usize;
        let mut seen = 0usize;
        for i in 0..ns {
            if sh_top[i] == e0_u {
                let tile_idx = base_tile + (seen / 16usize);
                let pos = seen % 16usize;
                let tm = tile_idx * 34usize;
                if pos == 0usize {
                    let rem = cnt0 - seen;
                    let tcnt = if rem >= 16usize { 16u32 } else { rem as u32 };
                    tile_meta[tm] = e0_u;
                    tile_meta[tm + 1usize] = tcnt;
                }
                tile_meta[tm + 2usize + pos * 2usize] = (i / ku) as u32;
                tile_meta[tm + 3usize + pos * 2usize] = (i % ku) as u32;
                seen += 1usize;
            }
        }
    }
    if cnt1 > 0usize {
        let base_tile = sh_off[e1] as usize;
        let mut seen = 0usize;
        for i in 0..ns {
            if sh_top[i] == e1_u {
                let tile_idx = base_tile + (seen / 16usize);
                let pos = seen % 16usize;
                let tm = tile_idx * 34usize;
                if pos == 0usize {
                    let rem = cnt1 - seen;
                    let tcnt = if rem >= 16usize { 16u32 } else { rem as u32 };
                    tile_meta[tm] = e1_u;
                    tile_meta[tm + 1usize] = tcnt;
                }
                tile_meta[tm + 2usize + pos * 2usize] = (i / ku) as u32;
                tile_meta[tm + 3usize + pos * 2usize] = (i % ku) as u32;
                seen += 1usize;
            }
        }
    }
}

pub fn moe_build_tiles16_gpu(
    dev: &UmaDevice,
    top_idx: &GpuBuffer,
    tile_meta: &GpuBuffer,
    tile_count: &GpuBuffer,
    n_slots: usize,
    k_used: usize,
) {
    assert!(n_slots <= 6144);
    unsafe {
        moe_build_tiles16_gpu_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(256),
            top_idx.as_arg(),
            tile_meta.as_arg(),
            tile_count.as_arg(),
            n_slots as u32,
            k_used as u32,
        );
    }
    dev.record_launch();
}

/// Sparse multi-token grouped Stage 1 GEMV for `U3_TMAC_64` (`B = 2..wmma_min-1`):
/// reads each active expert's weight block ONCE per 4-token chunk inside a tile (no WMMA lane waste).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_gate_up_u3_tmac_64_sparse_tile16_kernel(
    gate_bp: &[u32],
    gate_sc: &[u32],
    up_bp: &[u32],
    up_sc: &[u32],
    x_rot: &[f32],
    tile_meta: &[u32],
    tile_count: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] fuse_fwht: bool,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let plane_in_cube = PLANE_POS as usize;
    let n_planes = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let rq = (CUBE_POS_X as usize) * n_planes + plane_in_cube;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 64usize;

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let mut sh_fwht = Shared::<[f32]>::new_slice(32usize);

    let mut p0 = 0usize;
    while p0 < cnt {
        let rem = cnt - p0;
        let sub = if rem >= 4usize { 4usize } else { rem };
        let t0 = tile_meta[tm + 2usize + p0 * 2usize] as usize;
        let k0 = tile_meta[tm + 3usize + p0 * 2usize] as usize;
        let t1 = if sub >= 2usize {
            tile_meta[tm + 4usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k1 = if sub >= 2usize {
            tile_meta[tm + 5usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let t2 = if sub >= 3usize {
            tile_meta[tm + 6usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k2 = if sub >= 3usize {
            tile_meta[tm + 7usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let t3 = if sub == 4usize {
            tile_meta[tm + 8usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k3 = if sub == 4usize {
            tile_meta[tm + 9usize + p0 * 2usize] as usize
        } else {
            0usize
        };

        // Process 1 row/plane per sub-iteration? No, 1 row per token pass or 2 rows?
        // Accumulate 4 rows x 4 tokens = 16 f32s for gate + 16 f32s for up = 32 accumulators (fits well in Wave32 VGPRs).
        let mut g00 = 0.0f32;
        let mut g01 = 0.0f32;
        let mut g02 = 0.0f32;
        let mut g03 = 0.0f32;
        let mut g10 = 0.0f32;
        let mut g11 = 0.0f32;
        let mut g12 = 0.0f32;
        let mut g13 = 0.0f32;
        let mut g20 = 0.0f32;
        let mut g21 = 0.0f32;
        let mut g22 = 0.0f32;
        let mut g23 = 0.0f32;
        let mut g30 = 0.0f32;
        let mut g31 = 0.0f32;
        let mut g32 = 0.0f32;
        let mut g33 = 0.0f32;

        let mut u00 = 0.0f32;
        let mut u01 = 0.0f32;
        let mut u02 = 0.0f32;
        let mut u03 = 0.0f32;
        let mut u10 = 0.0f32;
        let mut u11 = 0.0f32;
        let mut u12 = 0.0f32;
        let mut u13 = 0.0f32;
        let mut u20 = 0.0f32;
        let mut u21 = 0.0f32;
        let mut u22 = 0.0f32;
        let mut u23 = 0.0f32;
        let mut u30 = 0.0f32;
        let mut u31 = 0.0f32;
        let mut u32 = 0.0f32;
        let mut u33 = 0.0f32;

        if row0 < dff_u {
            let r0_off = row0 * bpr * 6usize;
            let r1_off = if row0 + 1usize < dff_u {
                (row0 + 1usize) * bpr * 6usize
            } else {
                r0_off
            };
            let r2_off = if row0 + 2usize < dff_u {
                (row0 + 2usize) * bpr * 6usize
            } else {
                r0_off
            };
            let r3_off = if row0 + 3usize < dff_u {
                (row0 + 3usize) * bpr * 6usize
            } else {
                r0_off
            };

            let mut b_idx = lane;
            while b_idx < bpr {
                let g_sp = gate_sc[sc_base + rq * bpr + b_idx];
                let u_sp = up_sc[sc_base + rq * bpr + b_idx];
                let gs0 = unpack_ue5m3(g_sp);
                let gs1 = unpack_ue5m3(g_sp >> 8u32);
                let gs2 = unpack_ue5m3(g_sp >> 16u32);
                let gs3 = unpack_ue5m3(g_sp >> 24u32);
                let us0 = unpack_ue5m3(u_sp);
                let us1 = unpack_ue5m3(u_sp >> 8u32);
                let us2 = unpack_ue5m3(u_sp >> 16u32);
                let us3 = unpack_ue5m3(u_sp >> 24u32);

                let mut dg00 = 0.0f32;
                let mut dg01 = 0.0f32;
                let mut dg02 = 0.0f32;
                let mut dg03 = 0.0f32;
                let mut dg10 = 0.0f32;
                let mut dg11 = 0.0f32;
                let mut dg12 = 0.0f32;
                let mut dg13 = 0.0f32;
                let mut dg20 = 0.0f32;
                let mut dg21 = 0.0f32;
                let mut dg22 = 0.0f32;
                let mut dg23 = 0.0f32;
                let mut dg30 = 0.0f32;
                let mut dg31 = 0.0f32;
                let mut dg32 = 0.0f32;
                let mut dg33 = 0.0f32;

                let mut du00 = 0.0f32;
                let mut du01 = 0.0f32;
                let mut du02 = 0.0f32;
                let mut du03 = 0.0f32;
                let mut du10 = 0.0f32;
                let mut du11 = 0.0f32;
                let mut du12 = 0.0f32;
                let mut du13 = 0.0f32;
                let mut du20 = 0.0f32;
                let mut du21 = 0.0f32;
                let mut du22 = 0.0f32;
                let mut du23 = 0.0f32;
                let mut du30 = 0.0f32;
                let mut du31 = 0.0f32;
                let mut du32 = 0.0f32;
                let mut du33 = 0.0f32;

                for half in 0..2usize {
                    let bp_off = b_idx * 6usize + half * 3usize;
                    let mut gm2_0 = gate_bp[bp_base + r0_off + bp_off];
                    let mut gm1_0 = gate_bp[bp_base + r0_off + bp_off + 1usize];
                    let mut gm0_0 = gate_bp[bp_base + r0_off + bp_off + 2usize];
                    let mut gm2_1 = gate_bp[bp_base + r1_off + bp_off];
                    let mut gm1_1 = gate_bp[bp_base + r1_off + bp_off + 1usize];
                    let mut gm0_1 = gate_bp[bp_base + r1_off + bp_off + 2usize];
                    let mut gm2_2 = gate_bp[bp_base + r2_off + bp_off];
                    let mut gm1_2 = gate_bp[bp_base + r2_off + bp_off + 1usize];
                    let mut gm0_2 = gate_bp[bp_base + r2_off + bp_off + 2usize];
                    let mut gm2_3 = gate_bp[bp_base + r3_off + bp_off];
                    let mut gm1_3 = gate_bp[bp_base + r3_off + bp_off + 1usize];
                    let mut gm0_3 = gate_bp[bp_base + r3_off + bp_off + 2usize];

                    let mut um2_0 = up_bp[bp_base + r0_off + bp_off];
                    let mut um1_0 = up_bp[bp_base + r0_off + bp_off + 1usize];
                    let mut um0_0 = up_bp[bp_base + r0_off + bp_off + 2usize];
                    let mut um2_1 = up_bp[bp_base + r1_off + bp_off];
                    let mut um1_1 = up_bp[bp_base + r1_off + bp_off + 1usize];
                    let mut um0_1 = up_bp[bp_base + r1_off + bp_off + 2usize];
                    let mut um2_2 = up_bp[bp_base + r2_off + bp_off];
                    let mut um1_2 = up_bp[bp_base + r2_off + bp_off + 1usize];
                    let mut um0_2 = up_bp[bp_base + r2_off + bp_off + 2usize];
                    let mut um2_3 = up_bp[bp_base + r3_off + bp_off];
                    let mut um1_3 = up_bp[bp_base + r3_off + bp_off + 1usize];
                    let mut um0_3 = up_bp[bp_base + r3_off + bp_off + 2usize];

                    let k_base = b_idx * 64usize + half * 32usize;
                    for i in 0..32usize {
                        let gw0 = f32::cast_from(
                            ((gm2_0 & 1u32) << 2u32) | ((gm1_0 & 1u32) << 1u32) | (gm0_0 & 1u32),
                        ) - 3.5f32;
                        let gw1 = f32::cast_from(
                            ((gm2_1 & 1u32) << 2u32) | ((gm1_1 & 1u32) << 1u32) | (gm0_1 & 1u32),
                        ) - 3.5f32;
                        let gw2 = f32::cast_from(
                            ((gm2_2 & 1u32) << 2u32) | ((gm1_2 & 1u32) << 1u32) | (gm0_2 & 1u32),
                        ) - 3.5f32;
                        let gw3 = f32::cast_from(
                            ((gm2_3 & 1u32) << 2u32) | ((gm1_3 & 1u32) << 1u32) | (gm0_3 & 1u32),
                        ) - 3.5f32;
                        let uw0 = f32::cast_from(
                            ((um2_0 & 1u32) << 2u32) | ((um1_0 & 1u32) << 1u32) | (um0_0 & 1u32),
                        ) - 3.5f32;
                        let uw1 = f32::cast_from(
                            ((um2_1 & 1u32) << 2u32) | ((um1_1 & 1u32) << 1u32) | (um0_1 & 1u32),
                        ) - 3.5f32;
                        let uw2 = f32::cast_from(
                            ((um2_2 & 1u32) << 2u32) | ((um1_2 & 1u32) << 1u32) | (um0_2 & 1u32),
                        ) - 3.5f32;
                        let uw3 = f32::cast_from(
                            ((um2_3 & 1u32) << 2u32) | ((um1_3 & 1u32) << 1u32) | (um0_3 & 1u32),
                        ) - 3.5f32;

                        let xv0 = x_rot[t0 * h_u + k_base + i];
                        dg00 = fma(gw0, xv0, dg00);
                        dg10 = fma(gw1, xv0, dg10);
                        dg20 = fma(gw2, xv0, dg20);
                        dg30 = fma(gw3, xv0, dg30);
                        du00 = fma(uw0, xv0, du00);
                        du10 = fma(uw1, xv0, du10);
                        du20 = fma(uw2, xv0, du20);
                        du30 = fma(uw3, xv0, du30);

                        if sub >= 2usize {
                            let xv1 = x_rot[t1 * h_u + k_base + i];
                            dg01 = fma(gw0, xv1, dg01);
                            dg11 = fma(gw1, xv1, dg11);
                            dg21 = fma(gw2, xv1, dg21);
                            dg31 = fma(gw3, xv1, dg31);
                            du01 = fma(uw0, xv1, du01);
                            du11 = fma(uw1, xv1, du11);
                            du21 = fma(uw2, xv1, du21);
                            du31 = fma(uw3, xv1, du31);
                        }
                        if sub >= 3usize {
                            let xv2 = x_rot[t2 * h_u + k_base + i];
                            dg02 = fma(gw0, xv2, dg02);
                            dg12 = fma(gw1, xv2, dg12);
                            dg22 = fma(gw2, xv2, dg22);
                            dg32 = fma(gw3, xv2, dg32);
                            du02 = fma(uw0, xv2, du02);
                            du12 = fma(uw1, xv2, du12);
                            du22 = fma(uw2, xv2, du22);
                            du32 = fma(uw3, xv2, du32);
                        }
                        if sub == 4usize {
                            let xv3 = x_rot[t3 * h_u + k_base + i];
                            dg03 = fma(gw0, xv3, dg03);
                            dg13 = fma(gw1, xv3, dg13);
                            dg23 = fma(gw2, xv3, dg23);
                            dg33 = fma(gw3, xv3, dg33);
                            du03 = fma(uw0, xv3, du03);
                            du13 = fma(uw1, xv3, du13);
                            du23 = fma(uw2, xv3, du23);
                            du33 = fma(uw3, xv3, du33);
                        }

                        gm2_0 >>= 1u32;
                        gm1_0 >>= 1u32;
                        gm0_0 >>= 1u32;
                        gm2_1 >>= 1u32;
                        gm1_1 >>= 1u32;
                        gm0_1 >>= 1u32;
                        gm2_2 >>= 1u32;
                        gm1_2 >>= 1u32;
                        gm0_2 >>= 1u32;
                        gm2_3 >>= 1u32;
                        gm1_3 >>= 1u32;
                        gm0_3 >>= 1u32;
                        um2_0 >>= 1u32;
                        um1_0 >>= 1u32;
                        um0_0 >>= 1u32;
                        um2_1 >>= 1u32;
                        um1_1 >>= 1u32;
                        um0_1 >>= 1u32;
                        um2_2 >>= 1u32;
                        um1_2 >>= 1u32;
                        um0_2 >>= 1u32;
                        um2_3 >>= 1u32;
                        um1_3 >>= 1u32;
                        um0_3 >>= 1u32;
                    }
                }

                g00 += gs0 * dg00;
                g10 += gs1 * dg10;
                g20 += gs2 * dg20;
                g30 += gs3 * dg30;
                u00 += us0 * du00;
                u10 += us1 * du10;
                u20 += us2 * du20;
                u30 += us3 * du30;
                if sub >= 2usize {
                    g01 += gs0 * dg01;
                    g11 += gs1 * dg11;
                    g21 += gs2 * dg21;
                    g31 += gs3 * dg31;
                    u01 += us0 * du01;
                    u11 += us1 * du11;
                    u21 += us2 * du21;
                    u31 += us3 * du31;
                }
                if sub >= 3usize {
                    g02 += gs0 * dg02;
                    g12 += gs1 * dg12;
                    g22 += gs2 * dg22;
                    g32 += gs3 * dg32;
                    u02 += us0 * du02;
                    u12 += us1 * du12;
                    u22 += us2 * du22;
                    u32 += us3 * du32;
                }
                if sub == 4usize {
                    g03 += gs0 * dg03;
                    g13 += gs1 * dg13;
                    g23 += gs2 * dg23;
                    g33 += gs3 * dg33;
                    u03 += us0 * du03;
                    u13 += us1 * du13;
                    u23 += us2 * du23;
                    u33 += us3 * du33;
                }
                b_idx += stride;
            }
        }

        let sg00 = plane_sum(g00);
        let sg10 = plane_sum(g10);
        let sg20 = plane_sum(g20);
        let sg30 = plane_sum(g30);
        let su00 = plane_sum(u00);
        let su10 = plane_sum(u10);
        let su20 = plane_sum(u20);
        let su30 = plane_sum(u30);
        let sg01 = plane_sum(g01);
        let sg11 = plane_sum(g11);
        let sg21 = plane_sum(g21);
        let sg31 = plane_sum(g31);
        let su01 = plane_sum(u01);
        let su11 = plane_sum(u11);
        let su21 = plane_sum(u21);
        let su31 = plane_sum(u31);
        let sg02 = plane_sum(g02);
        let sg12 = plane_sum(g12);
        let sg22 = plane_sum(g22);
        let sg32 = plane_sum(g32);
        let su02 = plane_sum(u02);
        let su12 = plane_sum(u12);
        let su22 = plane_sum(u22);
        let su32 = plane_sum(u32);
        let sg03 = plane_sum(g03);
        let sg13 = plane_sum(g13);
        let sg23 = plane_sum(g23);
        let sg33 = plane_sum(g33);
        let su03 = plane_sum(u03);
        let su13 = plane_sum(u13);
        let su23 = plane_sum(u23);
        let su33 = plane_sum(u33);

        if comptime!(fuse_fwht) {
            let block_row0 = (CUBE_POS_X as usize) * 32usize;
            let sl0 = (t0 * ku + k0) * dff_u + block_row0;
            if lane == 0usize {
                let p_off = plane_in_cube * 4usize;
                if row0 < dff_u {
                    sh_fwht[p_off] = swiglu_act_val(sg00, su00, alpha, limit, true);
                }
                if row0 + 1usize < dff_u {
                    sh_fwht[p_off + 1usize] = swiglu_act_val(sg10, su10, alpha, limit, true);
                }
                if row0 + 2usize < dff_u {
                    sh_fwht[p_off + 2usize] = swiglu_act_val(sg20, su20, alpha, limit, true);
                }
                if row0 + 3usize < dff_u {
                    sh_fwht[p_off + 3usize] = swiglu_act_val(sg30, su30, alpha, limit, true);
                }
            }
            sync_cube();
            if tid < 32usize && block_row0 + tid < dff_u {
                let rot = moe_shuffle_fwht32_lane(sh_fwht[tid], tid as u32);
                act_out[sl0 + tid] = rot;
            }
            sync_cube();
            if sub >= 2usize {
                let sl1 = (t1 * ku + k1) * dff_u + block_row0;
                if lane == 0usize {
                    let p_off = plane_in_cube * 4usize;
                    if row0 < dff_u {
                        sh_fwht[p_off] = swiglu_act_val(sg01, su01, alpha, limit, true);
                    }
                    if row0 + 1usize < dff_u {
                        sh_fwht[p_off + 1usize] = swiglu_act_val(sg11, su11, alpha, limit, true);
                    }
                    if row0 + 2usize < dff_u {
                        sh_fwht[p_off + 2usize] = swiglu_act_val(sg21, su21, alpha, limit, true);
                    }
                    if row0 + 3usize < dff_u {
                        sh_fwht[p_off + 3usize] = swiglu_act_val(sg31, su31, alpha, limit, true);
                    }
                }
                sync_cube();
                if tid < 32usize && block_row0 + tid < dff_u {
                    let rot = moe_shuffle_fwht32_lane(sh_fwht[tid], tid as u32);
                    act_out[sl1 + tid] = rot;
                }
                sync_cube();
            }
            if sub >= 3usize {
                let sl2 = (t2 * ku + k2) * dff_u + block_row0;
                if lane == 0usize {
                    let p_off = plane_in_cube * 4usize;
                    if row0 < dff_u {
                        sh_fwht[p_off] = swiglu_act_val(sg02, su02, alpha, limit, true);
                    }
                    if row0 + 1usize < dff_u {
                        sh_fwht[p_off + 1usize] = swiglu_act_val(sg12, su12, alpha, limit, true);
                    }
                    if row0 + 2usize < dff_u {
                        sh_fwht[p_off + 2usize] = swiglu_act_val(sg22, su22, alpha, limit, true);
                    }
                    if row0 + 3usize < dff_u {
                        sh_fwht[p_off + 3usize] = swiglu_act_val(sg32, su32, alpha, limit, true);
                    }
                }
                sync_cube();
                if tid < 32usize && block_row0 + tid < dff_u {
                    let rot = moe_shuffle_fwht32_lane(sh_fwht[tid], tid as u32);
                    act_out[sl2 + tid] = rot;
                }
                sync_cube();
            }
            if sub == 4usize {
                let sl3 = (t3 * ku + k3) * dff_u + block_row0;
                if lane == 0usize {
                    let p_off = plane_in_cube * 4usize;
                    if row0 < dff_u {
                        sh_fwht[p_off] = swiglu_act_val(sg03, su03, alpha, limit, true);
                    }
                    if row0 + 1usize < dff_u {
                        sh_fwht[p_off + 1usize] = swiglu_act_val(sg13, su13, alpha, limit, true);
                    }
                    if row0 + 2usize < dff_u {
                        sh_fwht[p_off + 2usize] = swiglu_act_val(sg23, su23, alpha, limit, true);
                    }
                    if row0 + 3usize < dff_u {
                        sh_fwht[p_off + 3usize] = swiglu_act_val(sg33, su33, alpha, limit, true);
                    }
                }
                sync_cube();
                if tid < 32usize && block_row0 + tid < dff_u {
                    let rot = moe_shuffle_fwht32_lane(sh_fwht[tid], tid as u32);
                    act_out[sl3 + tid] = rot;
                }
                sync_cube();
            }
        } else if lane == 0usize && row0 < dff_u {
            let sl0 = (t0 * ku + k0) * dff_u + row0;
            act_out[sl0] = swiglu_act_val(sg00, su00, alpha, limit, true);
            if row0 + 1usize < dff_u {
                act_out[sl0 + 1usize] = swiglu_act_val(sg10, su10, alpha, limit, true);
            }
            if row0 + 2usize < dff_u {
                act_out[sl0 + 2usize] = swiglu_act_val(sg20, su20, alpha, limit, true);
            }
            if row0 + 3usize < dff_u {
                act_out[sl0 + 3usize] = swiglu_act_val(sg30, su30, alpha, limit, true);
            }
            if sub >= 2usize {
                let sl1 = (t1 * ku + k1) * dff_u + row0;
                act_out[sl1] = swiglu_act_val(sg01, su01, alpha, limit, true);
                if row0 + 1usize < dff_u {
                    act_out[sl1 + 1usize] = swiglu_act_val(sg11, su11, alpha, limit, true);
                }
                if row0 + 2usize < dff_u {
                    act_out[sl1 + 2usize] = swiglu_act_val(sg21, su21, alpha, limit, true);
                }
                if row0 + 3usize < dff_u {
                    act_out[sl1 + 3usize] = swiglu_act_val(sg31, su31, alpha, limit, true);
                }
            }
            if sub >= 3usize {
                let sl2 = (t2 * ku + k2) * dff_u + row0;
                act_out[sl2] = swiglu_act_val(sg02, su02, alpha, limit, true);
                if row0 + 1usize < dff_u {
                    act_out[sl2 + 1usize] = swiglu_act_val(sg12, su12, alpha, limit, true);
                }
                if row0 + 2usize < dff_u {
                    act_out[sl2 + 2usize] = swiglu_act_val(sg22, su22, alpha, limit, true);
                }
                if row0 + 3usize < dff_u {
                    act_out[sl2 + 3usize] = swiglu_act_val(sg32, su32, alpha, limit, true);
                }
            }
            if sub == 4usize {
                let sl3 = (t3 * ku + k3) * dff_u + row0;
                act_out[sl3] = swiglu_act_val(sg03, su03, alpha, limit, true);
                if row0 + 1usize < dff_u {
                    act_out[sl3 + 1usize] = swiglu_act_val(sg13, su13, alpha, limit, true);
                }
                if row0 + 2usize < dff_u {
                    act_out[sl3 + 2usize] = swiglu_act_val(sg23, su23, alpha, limit, true);
                }
                if row0 + 3usize < dff_u {
                    act_out[sl3 + 3usize] = swiglu_act_val(sg33, su33, alpha, limit, true);
                }
            }
        }
        p0 += 4usize;
    }
}

/// Sparse multi-token grouped Stage 2 GEMV for `U3_TMAC_64` (`B = 2..wmma_min-1`):
/// writes per-slot projections to `slot_out` reading each expert's Down weights once per 4-token chunk.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_down_u3_tmac_64_sparse_tile16_kernel(
    down_bp: &[u32],
    down_sc: &[u32],
    act_rot: &[f32],
    tile_meta: &[u32],
    tile_count: &[u32],
    slot_out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let plane_in_cube = PLANE_POS as usize;
    let n_planes = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let rq = (CUBE_POS_X as usize) * n_planes + plane_in_cube;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let h_u = h as usize;
    if row0 >= h_u {
        terminate!();
    }
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 64usize;

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let r0_off = row0 * bpr * 6usize;
    let r1_off = if row0 + 1usize < h_u {
        (row0 + 1usize) * bpr * 6usize
    } else {
        r0_off
    };
    let r2_off = if row0 + 2usize < h_u {
        (row0 + 2usize) * bpr * 6usize
    } else {
        r0_off
    };
    let r3_off = if row0 + 3usize < h_u {
        (row0 + 3usize) * bpr * 6usize
    } else {
        r0_off
    };

    let mut p0 = 0usize;
    while p0 < cnt {
        let rem = cnt - p0;
        let sub = if rem >= 4usize { 4usize } else { rem };
        let t0 = tile_meta[tm + 2usize + p0 * 2usize] as usize;
        let k0 = tile_meta[tm + 3usize + p0 * 2usize] as usize;
        let t1 = if sub >= 2usize {
            tile_meta[tm + 4usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k1 = if sub >= 2usize {
            tile_meta[tm + 5usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let t2 = if sub >= 3usize {
            tile_meta[tm + 6usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k2 = if sub >= 3usize {
            tile_meta[tm + 7usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let t3 = if sub == 4usize {
            tile_meta[tm + 8usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k3 = if sub == 4usize {
            tile_meta[tm + 9usize + p0 * 2usize] as usize
        } else {
            0usize
        };

        let sl0 = t0 * ku + k0;
        let sl1 = t1 * ku + k1;
        let sl2 = t2 * ku + k2;
        let sl3 = t3 * ku + k3;

        let mut a00 = 0.0f32;
        let mut a01 = 0.0f32;
        let mut a02 = 0.0f32;
        let mut a03 = 0.0f32;
        let mut a10 = 0.0f32;
        let mut a11 = 0.0f32;
        let mut a12 = 0.0f32;
        let mut a13 = 0.0f32;
        let mut a20 = 0.0f32;
        let mut a21 = 0.0f32;
        let mut a22 = 0.0f32;
        let mut a23 = 0.0f32;
        let mut a30 = 0.0f32;
        let mut a31 = 0.0f32;
        let mut a32 = 0.0f32;
        let mut a33 = 0.0f32;

        let mut b_idx = lane;
        while b_idx < bpr {
            let sp = down_sc[sc_base + rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp);
            let s1 = unpack_ue5m3(sp >> 8u32);
            let s2 = unpack_ue5m3(sp >> 16u32);
            let s3 = unpack_ue5m3(sp >> 24u32);

            let mut d00 = 0.0f32;
            let mut d01 = 0.0f32;
            let mut d02 = 0.0f32;
            let mut d03 = 0.0f32;
            let mut d10 = 0.0f32;
            let mut d11 = 0.0f32;
            let mut d12 = 0.0f32;
            let mut d13 = 0.0f32;
            let mut d20 = 0.0f32;
            let mut d21 = 0.0f32;
            let mut d22 = 0.0f32;
            let mut d23 = 0.0f32;
            let mut d30 = 0.0f32;
            let mut d31 = 0.0f32;
            let mut d32 = 0.0f32;
            let mut d33 = 0.0f32;

            for half in 0..2usize {
                let bp_off = b_idx * 6usize + half * 3usize;
                let mut m2_0 = down_bp[bp_base + r0_off + bp_off];
                let mut m1_0 = down_bp[bp_base + r0_off + bp_off + 1usize];
                let mut m0_0 = down_bp[bp_base + r0_off + bp_off + 2usize];
                let mut m2_1 = down_bp[bp_base + r1_off + bp_off];
                let mut m1_1 = down_bp[bp_base + r1_off + bp_off + 1usize];
                let mut m0_1 = down_bp[bp_base + r1_off + bp_off + 2usize];
                let mut m2_2 = down_bp[bp_base + r2_off + bp_off];
                let mut m1_2 = down_bp[bp_base + r2_off + bp_off + 1usize];
                let mut m0_2 = down_bp[bp_base + r2_off + bp_off + 2usize];
                let mut m2_3 = down_bp[bp_base + r3_off + bp_off];
                let mut m1_3 = down_bp[bp_base + r3_off + bp_off + 1usize];
                let mut m0_3 = down_bp[bp_base + r3_off + bp_off + 2usize];

                let k_base = b_idx * 64usize + half * 32usize;
                for i in 0..32usize {
                    let w0 = f32::cast_from(
                        ((m2_0 & 1u32) << 2u32) | ((m1_0 & 1u32) << 1u32) | (m0_0 & 1u32),
                    ) - 3.5f32;
                    let w1 = f32::cast_from(
                        ((m2_1 & 1u32) << 2u32) | ((m1_1 & 1u32) << 1u32) | (m0_1 & 1u32),
                    ) - 3.5f32;
                    let w2 = f32::cast_from(
                        ((m2_2 & 1u32) << 2u32) | ((m1_2 & 1u32) << 1u32) | (m0_2 & 1u32),
                    ) - 3.5f32;
                    let w3 = f32::cast_from(
                        ((m2_3 & 1u32) << 2u32) | ((m1_3 & 1u32) << 1u32) | (m0_3 & 1u32),
                    ) - 3.5f32;

                    let xv0 = act_rot[sl0 * dff_u + k_base + i];
                    d00 = fma(w0, xv0, d00);
                    d10 = fma(w1, xv0, d10);
                    d20 = fma(w2, xv0, d20);
                    d30 = fma(w3, xv0, d30);
                    if sub >= 2usize {
                        let xv1 = act_rot[sl1 * dff_u + k_base + i];
                        d01 = fma(w0, xv1, d01);
                        d11 = fma(w1, xv1, d11);
                        d21 = fma(w2, xv1, d21);
                        d31 = fma(w3, xv1, d31);
                    }
                    if sub >= 3usize {
                        let xv2 = act_rot[sl2 * dff_u + k_base + i];
                        d02 = fma(w0, xv2, d02);
                        d12 = fma(w1, xv2, d12);
                        d22 = fma(w2, xv2, d22);
                        d32 = fma(w3, xv2, d32);
                    }
                    if sub == 4usize {
                        let xv3 = act_rot[sl3 * dff_u + k_base + i];
                        d03 = fma(w0, xv3, d03);
                        d13 = fma(w1, xv3, d13);
                        d23 = fma(w2, xv3, d23);
                        d33 = fma(w3, xv3, d33);
                    }
                    m2_0 >>= 1u32;
                    m1_0 >>= 1u32;
                    m0_0 >>= 1u32;
                    m2_1 >>= 1u32;
                    m1_1 >>= 1u32;
                    m0_1 >>= 1u32;
                    m2_2 >>= 1u32;
                    m1_2 >>= 1u32;
                    m0_2 >>= 1u32;
                    m2_3 >>= 1u32;
                    m1_3 >>= 1u32;
                    m0_3 >>= 1u32;
                }
            }

            a00 += s0 * d00;
            a10 += s1 * d10;
            a20 += s2 * d20;
            a30 += s3 * d30;
            if sub >= 2usize {
                a01 += s0 * d01;
                a11 += s1 * d11;
                a21 += s2 * d21;
                a31 += s3 * d31;
            }
            if sub >= 3usize {
                a02 += s0 * d02;
                a12 += s1 * d12;
                a22 += s2 * d22;
                a32 += s3 * d32;
            }
            if sub == 4usize {
                a03 += s0 * d03;
                a13 += s1 * d13;
                a23 += s2 * d23;
                a33 += s3 * d33;
            }
            b_idx += stride;
        }

        let r00 = plane_sum(a00);
        let r10 = plane_sum(a10);
        let r20 = plane_sum(a20);
        let r30 = plane_sum(a30);
        let r01 = plane_sum(a01);
        let r11 = plane_sum(a11);
        let r21 = plane_sum(a21);
        let r31 = plane_sum(a31);
        let r02 = plane_sum(a02);
        let r12 = plane_sum(a12);
        let r22 = plane_sum(a22);
        let r32 = plane_sum(a32);
        let r03 = plane_sum(a03);
        let r13 = plane_sum(a13);
        let r23 = plane_sum(a23);
        let r33 = plane_sum(a33);

        if lane == 0usize {
            let ob0 = sl0 * h_u + row0;
            slot_out[ob0] = r00;
            if row0 + 1usize < h_u {
                slot_out[ob0 + 1usize] = r10;
            }
            if row0 + 2usize < h_u {
                slot_out[ob0 + 2usize] = r20;
            }
            if row0 + 3usize < h_u {
                slot_out[ob0 + 3usize] = r30;
            }
            if sub >= 2usize {
                let ob1 = sl1 * h_u + row0;
                slot_out[ob1] = r01;
                if row0 + 1usize < h_u {
                    slot_out[ob1 + 1usize] = r11;
                }
                if row0 + 2usize < h_u {
                    slot_out[ob1 + 2usize] = r21;
                }
                if row0 + 3usize < h_u {
                    slot_out[ob1 + 3usize] = r31;
                }
            }
            if sub >= 3usize {
                let ob2 = sl2 * h_u + row0;
                slot_out[ob2] = r02;
                if row0 + 1usize < h_u {
                    slot_out[ob2 + 1usize] = r12;
                }
                if row0 + 2usize < h_u {
                    slot_out[ob2 + 2usize] = r22;
                }
                if row0 + 3usize < h_u {
                    slot_out[ob2 + 3usize] = r32;
                }
            }
            if sub == 4usize {
                let ob3 = sl3 * h_u + row0;
                slot_out[ob3] = r03;
                if row0 + 1usize < h_u {
                    slot_out[ob3 + 1usize] = r13;
                }
                if row0 + 2usize < h_u {
                    slot_out[ob3 + 2usize] = r23;
                }
                if row0 + 3usize < h_u {
                    slot_out[ob3 + 3usize] = r33;
                }
            }
        }
        p0 += 4usize;
    }
}

/// Sparse multi-token grouped Stage 1 GEMV for `U_PROG24` (`B = 2..wmma_min-1`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_gate_up_uprog24_sparse_tile16_kernel(
    gate_hi: &[u32],
    gate_lo: &[u32],
    gate_sc: &[u32],
    up_hi: &[u32],
    up_lo: &[u32],
    up_sc: &[u32],
    x_rot: &[f32],
    tile_meta: &[u32],
    tile_count: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
    #[comptime] fuse_fwht: bool,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let plane_in_cube = PLANE_POS as usize;
    let n_planes = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let rq = (CUBE_POS_X as usize) * n_planes + plane_in_cube;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 32usize;

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let mut sh_fwht = Shared::<[f32]>::new_slice(32usize);

    let mut p0 = 0usize;
    while p0 < cnt {
        let rem = cnt - p0;
        let sub = if rem >= 4usize { 4usize } else { rem };
        let t0 = tile_meta[tm + 2usize + p0 * 2usize] as usize;
        let k0 = tile_meta[tm + 3usize + p0 * 2usize] as usize;
        let t1 = if sub >= 2usize {
            tile_meta[tm + 4usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k1 = if sub >= 2usize {
            tile_meta[tm + 5usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let t2 = if sub >= 3usize {
            tile_meta[tm + 6usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k2 = if sub >= 3usize {
            tile_meta[tm + 7usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let t3 = if sub == 4usize {
            tile_meta[tm + 8usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k3 = if sub == 4usize {
            tile_meta[tm + 9usize + p0 * 2usize] as usize
        } else {
            0usize
        };

        let mut g00 = 0.0f32;
        let mut g01 = 0.0f32;
        let mut g02 = 0.0f32;
        let mut g03 = 0.0f32;
        let mut g10 = 0.0f32;
        let mut g11 = 0.0f32;
        let mut g12 = 0.0f32;
        let mut g13 = 0.0f32;
        let mut g20 = 0.0f32;
        let mut g21 = 0.0f32;
        let mut g22 = 0.0f32;
        let mut g23 = 0.0f32;
        let mut g30 = 0.0f32;
        let mut g31 = 0.0f32;
        let mut g32 = 0.0f32;
        let mut g33 = 0.0f32;
        let mut u00 = 0.0f32;
        let mut u01 = 0.0f32;
        let mut u02 = 0.0f32;
        let mut u03 = 0.0f32;
        let mut u10 = 0.0f32;
        let mut u11 = 0.0f32;
        let mut u12 = 0.0f32;
        let mut u13 = 0.0f32;
        let mut u20 = 0.0f32;
        let mut u21 = 0.0f32;
        let mut u22 = 0.0f32;
        let mut u23 = 0.0f32;
        let mut u30 = 0.0f32;
        let mut u31 = 0.0f32;
        let mut u32 = 0.0f32;
        let mut u33 = 0.0f32;

        if row0 < dff_u {
            let r0_off = row0 * bpr * 2usize;
            let r1_off = if row0 + 1usize < dff_u {
                (row0 + 1usize) * bpr * 2usize
            } else {
                r0_off
            };
            let r2_off = if row0 + 2usize < dff_u {
                (row0 + 2usize) * bpr * 2usize
            } else {
                r0_off
            };
            let r3_off = if row0 + 3usize < dff_u {
                (row0 + 3usize) * bpr * 2usize
            } else {
                r0_off
            };

            let mut b_idx = lane;
            while b_idx < bpr {
                let g_sp = gate_sc[sc_base + rq * bpr + b_idx];
                let u_sp = up_sc[sc_base + rq * bpr + b_idx];
                let gs0 = unpack_ue5m3(g_sp);
                let gs1 = unpack_ue5m3(g_sp >> 8u32);
                let gs2 = unpack_ue5m3(g_sp >> 16u32);
                let gs3 = unpack_ue5m3(g_sp >> 24u32);
                let us0 = unpack_ue5m3(u_sp);
                let us1 = unpack_ue5m3(u_sp >> 8u32);
                let us2 = unpack_ue5m3(u_sp >> 16u32);
                let us3 = unpack_ue5m3(u_sp >> 24u32);

                let mut dg00 = 0.0f32;
                let mut dg01 = 0.0f32;
                let mut dg02 = 0.0f32;
                let mut dg03 = 0.0f32;
                let mut dg10 = 0.0f32;
                let mut dg11 = 0.0f32;
                let mut dg12 = 0.0f32;
                let mut dg13 = 0.0f32;
                let mut dg20 = 0.0f32;
                let mut dg21 = 0.0f32;
                let mut dg22 = 0.0f32;
                let mut dg23 = 0.0f32;
                let mut dg30 = 0.0f32;
                let mut dg31 = 0.0f32;
                let mut dg32 = 0.0f32;
                let mut dg33 = 0.0f32;
                let mut du00 = 0.0f32;
                let mut du01 = 0.0f32;
                let mut du02 = 0.0f32;
                let mut du03 = 0.0f32;
                let mut du10 = 0.0f32;
                let mut du11 = 0.0f32;
                let mut du12 = 0.0f32;
                let mut du13 = 0.0f32;
                let mut du20 = 0.0f32;
                let mut du21 = 0.0f32;
                let mut du22 = 0.0f32;
                let mut du23 = 0.0f32;
                let mut du30 = 0.0f32;
                let mut du31 = 0.0f32;
                let mut du32 = 0.0f32;
                let mut du33 = 0.0f32;
                let mut sx0 = 0.0f32;
                let mut sx1 = 0.0f32;
                let mut sx2 = 0.0f32;
                let mut sx3 = 0.0f32;

                for half in 0..2usize {
                    let bp_off = b_idx * 2usize + half;
                    let mut gh0 = gate_hi[bp_base + r0_off + bp_off];
                    let mut gl0 = gate_lo[bp_base + r0_off + bp_off];
                    let mut gh1 = gate_hi[bp_base + r1_off + bp_off];
                    let mut gl1 = gate_lo[bp_base + r1_off + bp_off];
                    let mut gh2 = gate_hi[bp_base + r2_off + bp_off];
                    let mut gl2 = gate_lo[bp_base + r2_off + bp_off];
                    let mut gh3 = gate_hi[bp_base + r3_off + bp_off];
                    let mut gl3 = gate_lo[bp_base + r3_off + bp_off];

                    let mut uh0 = up_hi[bp_base + r0_off + bp_off];
                    let mut ul0 = up_lo[bp_base + r0_off + bp_off];
                    let mut uh1 = up_hi[bp_base + r1_off + bp_off];
                    let mut ul1 = up_lo[bp_base + r1_off + bp_off];
                    let mut uh2 = up_hi[bp_base + r2_off + bp_off];
                    let mut ul2 = up_lo[bp_base + r2_off + bp_off];
                    let mut uh3 = up_hi[bp_base + r3_off + bp_off];
                    let mut ul3 = up_lo[bp_base + r3_off + bp_off];

                    let k_base = b_idx * 32usize + half * 16usize;
                    for i in 0..16usize {
                        let gw0 = f32::cast_from(((gh0 & 3u32) << 2u32) | (gl0 & 3u32));
                        let gw1 = f32::cast_from(((gh1 & 3u32) << 2u32) | (gl1 & 3u32));
                        let gw2 = f32::cast_from(((gh2 & 3u32) << 2u32) | (gl2 & 3u32));
                        let gw3 = f32::cast_from(((gh3 & 3u32) << 2u32) | (gl3 & 3u32));
                        let uw0 = f32::cast_from(((uh0 & 3u32) << 2u32) | (ul0 & 3u32));
                        let uw1 = f32::cast_from(((uh1 & 3u32) << 2u32) | (ul1 & 3u32));
                        let uw2 = f32::cast_from(((uh2 & 3u32) << 2u32) | (ul2 & 3u32));
                        let uw3 = f32::cast_from(((uh3 & 3u32) << 2u32) | (ul3 & 3u32));

                        let xv0 = x_rot[t0 * h_u + k_base + i];
                        sx0 += xv0;
                        dg00 = fma(gw0, xv0, dg00);
                        dg10 = fma(gw1, xv0, dg10);
                        dg20 = fma(gw2, xv0, dg20);
                        dg30 = fma(gw3, xv0, dg30);
                        du00 = fma(uw0, xv0, du00);
                        du10 = fma(uw1, xv0, du10);
                        du20 = fma(uw2, xv0, du20);
                        du30 = fma(uw3, xv0, du30);

                        if sub >= 2usize {
                            let xv1 = x_rot[t1 * h_u + k_base + i];
                            sx1 += xv1;
                            dg01 = fma(gw0, xv1, dg01);
                            dg11 = fma(gw1, xv1, dg11);
                            dg21 = fma(gw2, xv1, dg21);
                            dg31 = fma(gw3, xv1, dg31);
                            du01 = fma(uw0, xv1, du01);
                            du11 = fma(uw1, xv1, du11);
                            du21 = fma(uw2, xv1, du21);
                            du31 = fma(uw3, xv1, du31);
                        }
                        if sub >= 3usize {
                            let xv2 = x_rot[t2 * h_u + k_base + i];
                            sx2 += xv2;
                            dg02 = fma(gw0, xv2, dg02);
                            dg12 = fma(gw1, xv2, dg12);
                            dg22 = fma(gw2, xv2, dg22);
                            dg32 = fma(gw3, xv2, dg32);
                            du02 = fma(uw0, xv2, du02);
                            du12 = fma(uw1, xv2, du12);
                            du22 = fma(uw2, xv2, du22);
                            du32 = fma(uw3, xv2, du32);
                        }
                        if sub == 4usize {
                            let xv3 = x_rot[t3 * h_u + k_base + i];
                            sx3 += xv3;
                            dg03 = fma(gw0, xv3, dg03);
                            dg13 = fma(gw1, xv3, dg13);
                            dg23 = fma(gw2, xv3, dg23);
                            dg33 = fma(gw3, xv3, dg33);
                            du03 = fma(uw0, xv3, du03);
                            du13 = fma(uw1, xv3, du13);
                            du23 = fma(uw2, xv3, du23);
                            du33 = fma(uw3, xv3, du33);
                        }

                        gh0 >>= 2u32;
                        gl0 >>= 2u32;
                        gh1 >>= 2u32;
                        gl1 >>= 2u32;
                        gh2 >>= 2u32;
                        gl2 >>= 2u32;
                        gh3 >>= 2u32;
                        gl3 >>= 2u32;
                        uh0 >>= 2u32;
                        ul0 >>= 2u32;
                        uh1 >>= 2u32;
                        ul1 >>= 2u32;
                        uh2 >>= 2u32;
                        ul2 >>= 2u32;
                        uh3 >>= 2u32;
                        ul3 >>= 2u32;
                    }
                }

                let bx0 = 7.5f32 * sx0;
                g00 = fma(gs0, dg00 - bx0, g00);
                g10 = fma(gs1, dg10 - bx0, g10);
                g20 = fma(gs2, dg20 - bx0, g20);
                g30 = fma(gs3, dg30 - bx0, g30);
                u00 = fma(us0, du00 - bx0, u00);
                u10 = fma(us1, du10 - bx0, u10);
                u20 = fma(us2, du20 - bx0, u20);
                u30 = fma(us3, du30 - bx0, u30);
                if sub >= 2usize {
                    let bx1 = 7.5f32 * sx1;
                    g01 = fma(gs0, dg01 - bx1, g01);
                    g11 = fma(gs1, dg11 - bx1, g11);
                    g21 = fma(gs2, dg21 - bx1, g21);
                    g31 = fma(gs3, dg31 - bx1, g31);
                    u01 = fma(us0, du01 - bx1, u01);
                    u11 = fma(us1, du11 - bx1, u11);
                    u21 = fma(us2, du21 - bx1, u21);
                    u31 = fma(us3, du31 - bx1, u31);
                }
                if sub >= 3usize {
                    let bx2 = 7.5f32 * sx2;
                    g02 = fma(gs0, dg02 - bx2, g02);
                    g12 = fma(gs1, dg12 - bx2, g12);
                    g22 = fma(gs2, dg22 - bx2, g22);
                    g32 = fma(gs3, dg32 - bx2, g32);
                    u02 = fma(us0, du02 - bx2, u02);
                    u12 = fma(us1, du12 - bx2, u12);
                    u22 = fma(us2, du22 - bx2, u22);
                    u32 = fma(us3, du32 - bx2, u32);
                }
                if sub == 4usize {
                    let bx3 = 7.5f32 * sx3;
                    g03 = fma(gs0, dg03 - bx3, g03);
                    g13 = fma(gs1, dg13 - bx3, g13);
                    g23 = fma(gs2, dg23 - bx3, g23);
                    g33 = fma(gs3, dg33 - bx3, g33);
                    u03 = fma(us0, du03 - bx3, u03);
                    u13 = fma(us1, du13 - bx3, u13);
                    u23 = fma(us2, du23 - bx3, u23);
                    u33 = fma(us3, du33 - bx3, u33);
                }
                b_idx += stride;
            }
        }

        let sg00 = plane_sum(g00);
        let sg10 = plane_sum(g10);
        let sg20 = plane_sum(g20);
        let sg30 = plane_sum(g30);
        let su00 = plane_sum(u00);
        let su10 = plane_sum(u10);
        let su20 = plane_sum(u20);
        let su30 = plane_sum(u30);
        let sg01 = plane_sum(g01);
        let sg11 = plane_sum(g11);
        let sg21 = plane_sum(g21);
        let sg31 = plane_sum(g31);
        let su01 = plane_sum(u01);
        let su11 = plane_sum(u11);
        let su21 = plane_sum(u21);
        let su31 = plane_sum(u31);
        let sg02 = plane_sum(g02);
        let sg12 = plane_sum(g12);
        let sg22 = plane_sum(g22);
        let sg32 = plane_sum(g32);
        let su02 = plane_sum(u02);
        let su12 = plane_sum(u12);
        let su22 = plane_sum(u22);
        let su32 = plane_sum(u32);
        let sg03 = plane_sum(g03);
        let sg13 = plane_sum(g13);
        let sg23 = plane_sum(g23);
        let sg33 = plane_sum(g33);
        let su03 = plane_sum(u03);
        let su13 = plane_sum(u13);
        let su23 = plane_sum(u23);
        let su33 = plane_sum(u33);

        if comptime!(fuse_fwht) {
            let block_row0 = (CUBE_POS_X as usize) * 32usize;
            let sl0 = (t0 * ku + k0) * dff_u + block_row0;
            if lane == 0usize {
                let p_off = plane_in_cube * 4usize;
                if row0 < dff_u {
                    sh_fwht[p_off] = moe_act_val(sg00, su00, alpha, limit, act_kind);
                }
                if row0 + 1usize < dff_u {
                    sh_fwht[p_off + 1usize] = moe_act_val(sg10, su10, alpha, limit, act_kind);
                }
                if row0 + 2usize < dff_u {
                    sh_fwht[p_off + 2usize] = moe_act_val(sg20, su20, alpha, limit, act_kind);
                }
                if row0 + 3usize < dff_u {
                    sh_fwht[p_off + 3usize] = moe_act_val(sg30, su30, alpha, limit, act_kind);
                }
            }
            sync_cube();
            if tid < 32usize && block_row0 + tid < dff_u {
                act_out[sl0 + tid] = moe_shuffle_fwht32_lane(sh_fwht[tid], tid as u32);
            }
            sync_cube();
            if sub >= 2usize {
                let sl1 = (t1 * ku + k1) * dff_u + block_row0;
                if lane == 0usize {
                    let p_off = plane_in_cube * 4usize;
                    if row0 < dff_u {
                        sh_fwht[p_off] = moe_act_val(sg01, su01, alpha, limit, act_kind);
                    }
                    if row0 + 1usize < dff_u {
                        sh_fwht[p_off + 1usize] = moe_act_val(sg11, su11, alpha, limit, act_kind);
                    }
                    if row0 + 2usize < dff_u {
                        sh_fwht[p_off + 2usize] = moe_act_val(sg21, su21, alpha, limit, act_kind);
                    }
                    if row0 + 3usize < dff_u {
                        sh_fwht[p_off + 3usize] = moe_act_val(sg31, su31, alpha, limit, act_kind);
                    }
                }
                sync_cube();
                if tid < 32usize && block_row0 + tid < dff_u {
                    act_out[sl1 + tid] = moe_shuffle_fwht32_lane(sh_fwht[tid], tid as u32);
                }
                sync_cube();
            }
            if sub >= 3usize {
                let sl2 = (t2 * ku + k2) * dff_u + block_row0;
                if lane == 0usize {
                    let p_off = plane_in_cube * 4usize;
                    if row0 < dff_u {
                        sh_fwht[p_off] = moe_act_val(sg02, su02, alpha, limit, act_kind);
                    }
                    if row0 + 1usize < dff_u {
                        sh_fwht[p_off + 1usize] = moe_act_val(sg12, su12, alpha, limit, act_kind);
                    }
                    if row0 + 2usize < dff_u {
                        sh_fwht[p_off + 2usize] = moe_act_val(sg22, su22, alpha, limit, act_kind);
                    }
                    if row0 + 3usize < dff_u {
                        sh_fwht[p_off + 3usize] = moe_act_val(sg32, su32, alpha, limit, act_kind);
                    }
                }
                sync_cube();
                if tid < 32usize && block_row0 + tid < dff_u {
                    act_out[sl2 + tid] = moe_shuffle_fwht32_lane(sh_fwht[tid], tid as u32);
                }
                sync_cube();
            }
            if sub == 4usize {
                let sl3 = (t3 * ku + k3) * dff_u + block_row0;
                if lane == 0usize {
                    let p_off = plane_in_cube * 4usize;
                    if row0 < dff_u {
                        sh_fwht[p_off] = moe_act_val(sg03, su03, alpha, limit, act_kind);
                    }
                    if row0 + 1usize < dff_u {
                        sh_fwht[p_off + 1usize] = moe_act_val(sg13, su13, alpha, limit, act_kind);
                    }
                    if row0 + 2usize < dff_u {
                        sh_fwht[p_off + 2usize] = moe_act_val(sg23, su23, alpha, limit, act_kind);
                    }
                    if row0 + 3usize < dff_u {
                        sh_fwht[p_off + 3usize] = moe_act_val(sg33, su33, alpha, limit, act_kind);
                    }
                }
                sync_cube();
                if tid < 32usize && block_row0 + tid < dff_u {
                    act_out[sl3 + tid] = moe_shuffle_fwht32_lane(sh_fwht[tid], tid as u32);
                }
                sync_cube();
            }
        } else if lane == 0usize && row0 < dff_u {
            let sl0 = (t0 * ku + k0) * dff_u + row0;
            act_out[sl0] = moe_act_val(sg00, su00, alpha, limit, act_kind);
            if row0 + 1usize < dff_u {
                act_out[sl0 + 1usize] = moe_act_val(sg10, su10, alpha, limit, act_kind);
            }
            if row0 + 2usize < dff_u {
                act_out[sl0 + 2usize] = moe_act_val(sg20, su20, alpha, limit, act_kind);
            }
            if row0 + 3usize < dff_u {
                act_out[sl0 + 3usize] = moe_act_val(sg30, su30, alpha, limit, act_kind);
            }
            if sub >= 2usize {
                let sl1 = (t1 * ku + k1) * dff_u + row0;
                act_out[sl1] = moe_act_val(sg01, su01, alpha, limit, act_kind);
                if row0 + 1usize < dff_u {
                    act_out[sl1 + 1usize] = moe_act_val(sg11, su11, alpha, limit, act_kind);
                }
                if row0 + 2usize < dff_u {
                    act_out[sl1 + 2usize] = moe_act_val(sg21, su21, alpha, limit, act_kind);
                }
                if row0 + 3usize < dff_u {
                    act_out[sl1 + 3usize] = moe_act_val(sg31, su31, alpha, limit, act_kind);
                }
            }
            if sub >= 3usize {
                let sl2 = (t2 * ku + k2) * dff_u + row0;
                act_out[sl2] = moe_act_val(sg02, su02, alpha, limit, act_kind);
                if row0 + 1usize < dff_u {
                    act_out[sl2 + 1usize] = moe_act_val(sg12, su12, alpha, limit, act_kind);
                }
                if row0 + 2usize < dff_u {
                    act_out[sl2 + 2usize] = moe_act_val(sg22, su22, alpha, limit, act_kind);
                }
                if row0 + 3usize < dff_u {
                    act_out[sl2 + 3usize] = moe_act_val(sg32, su32, alpha, limit, act_kind);
                }
            }
            if sub == 4usize {
                let sl3 = (t3 * ku + k3) * dff_u + row0;
                act_out[sl3] = moe_act_val(sg03, su03, alpha, limit, act_kind);
                if row0 + 1usize < dff_u {
                    act_out[sl3 + 1usize] = moe_act_val(sg13, su13, alpha, limit, act_kind);
                }
                if row0 + 2usize < dff_u {
                    act_out[sl3 + 2usize] = moe_act_val(sg23, su23, alpha, limit, act_kind);
                }
                if row0 + 3usize < dff_u {
                    act_out[sl3 + 3usize] = moe_act_val(sg33, su33, alpha, limit, act_kind);
                }
            }
        }
        p0 += 4usize;
    }
}

/// Sparse multi-token grouped Stage 2 GEMV for `U_PROG24` (`B = 2..wmma_min-1`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_down_uprog24_sparse_tile16_kernel(
    down_hi: &[u32],
    down_lo: &[u32],
    down_sc: &[u32],
    act_rot: &[f32],
    tile_meta: &[u32],
    tile_count: &[u32],
    slot_out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let plane_in_cube = PLANE_POS as usize;
    let n_planes = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let rq = (CUBE_POS_X as usize) * n_planes + plane_in_cube;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let h_u = h as usize;
    if row0 >= h_u {
        terminate!();
    }
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 32usize;

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let r0_off = row0 * bpr * 2usize;
    let r1_off = if row0 + 1usize < h_u {
        (row0 + 1usize) * bpr * 2usize
    } else {
        r0_off
    };
    let r2_off = if row0 + 2usize < h_u {
        (row0 + 2usize) * bpr * 2usize
    } else {
        r0_off
    };
    let r3_off = if row0 + 3usize < h_u {
        (row0 + 3usize) * bpr * 2usize
    } else {
        r0_off
    };

    let mut p0 = 0usize;
    while p0 < cnt {
        let rem = cnt - p0;
        let sub = if rem >= 4usize { 4usize } else { rem };
        let t0 = tile_meta[tm + 2usize + p0 * 2usize] as usize;
        let k0 = tile_meta[tm + 3usize + p0 * 2usize] as usize;
        let t1 = if sub >= 2usize {
            tile_meta[tm + 4usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k1 = if sub >= 2usize {
            tile_meta[tm + 5usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let t2 = if sub >= 3usize {
            tile_meta[tm + 6usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k2 = if sub >= 3usize {
            tile_meta[tm + 7usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let t3 = if sub == 4usize {
            tile_meta[tm + 8usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k3 = if sub == 4usize {
            tile_meta[tm + 9usize + p0 * 2usize] as usize
        } else {
            0usize
        };

        let sl0 = t0 * ku + k0;
        let sl1 = t1 * ku + k1;
        let sl2 = t2 * ku + k2;
        let sl3 = t3 * ku + k3;

        let mut a00 = 0.0f32;
        let mut a01 = 0.0f32;
        let mut a02 = 0.0f32;
        let mut a03 = 0.0f32;
        let mut a10 = 0.0f32;
        let mut a11 = 0.0f32;
        let mut a12 = 0.0f32;
        let mut a13 = 0.0f32;
        let mut a20 = 0.0f32;
        let mut a21 = 0.0f32;
        let mut a22 = 0.0f32;
        let mut a23 = 0.0f32;
        let mut a30 = 0.0f32;
        let mut a31 = 0.0f32;
        let mut a32 = 0.0f32;
        let mut a33 = 0.0f32;

        let mut b_idx = lane;
        while b_idx < bpr {
            let sp = down_sc[sc_base + rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp);
            let s1 = unpack_ue5m3(sp >> 8u32);
            let s2 = unpack_ue5m3(sp >> 16u32);
            let s3 = unpack_ue5m3(sp >> 24u32);

            let mut d00 = 0.0f32;
            let mut d01 = 0.0f32;
            let mut d02 = 0.0f32;
            let mut d03 = 0.0f32;
            let mut d10 = 0.0f32;
            let mut d11 = 0.0f32;
            let mut d12 = 0.0f32;
            let mut d13 = 0.0f32;
            let mut d20 = 0.0f32;
            let mut d21 = 0.0f32;
            let mut d22 = 0.0f32;
            let mut d23 = 0.0f32;
            let mut d30 = 0.0f32;
            let mut d31 = 0.0f32;
            let mut d32 = 0.0f32;
            let mut d33 = 0.0f32;
            let mut sx0 = 0.0f32;
            let mut sx1 = 0.0f32;
            let mut sx2 = 0.0f32;
            let mut sx3 = 0.0f32;

            for half in 0..2usize {
                let bp_off = b_idx * 2usize + half;
                let mut h0 = down_hi[bp_base + r0_off + bp_off];
                let mut l0 = down_lo[bp_base + r0_off + bp_off];
                let mut h1 = down_hi[bp_base + r1_off + bp_off];
                let mut l1 = down_lo[bp_base + r1_off + bp_off];
                let mut h2 = down_hi[bp_base + r2_off + bp_off];
                let mut l2 = down_lo[bp_base + r2_off + bp_off];
                let mut h3 = down_hi[bp_base + r3_off + bp_off];
                let mut l3 = down_lo[bp_base + r3_off + bp_off];

                let k_base = b_idx * 32usize + half * 16usize;
                for i in 0..16usize {
                    let w0 = f32::cast_from(((h0 & 3u32) << 2u32) | (l0 & 3u32));
                    let w1 = f32::cast_from(((h1 & 3u32) << 2u32) | (l1 & 3u32));
                    let w2 = f32::cast_from(((h2 & 3u32) << 2u32) | (l2 & 3u32));
                    let w3 = f32::cast_from(((h3 & 3u32) << 2u32) | (l3 & 3u32));

                    let xv0 = act_rot[sl0 * dff_u + k_base + i];
                    sx0 += xv0;
                    d00 = fma(w0, xv0, d00);
                    d10 = fma(w1, xv0, d10);
                    d20 = fma(w2, xv0, d20);
                    d30 = fma(w3, xv0, d30);
                    if sub >= 2usize {
                        let xv1 = act_rot[sl1 * dff_u + k_base + i];
                        sx1 += xv1;
                        d01 = fma(w0, xv1, d01);
                        d11 = fma(w1, xv1, d11);
                        d21 = fma(w2, xv1, d21);
                        d31 = fma(w3, xv1, d31);
                    }
                    if sub >= 3usize {
                        let xv2 = act_rot[sl2 * dff_u + k_base + i];
                        sx2 += xv2;
                        d02 = fma(w0, xv2, d02);
                        d12 = fma(w1, xv2, d12);
                        d22 = fma(w2, xv2, d22);
                        d32 = fma(w3, xv2, d32);
                    }
                    if sub == 4usize {
                        let xv3 = act_rot[sl3 * dff_u + k_base + i];
                        sx3 += xv3;
                        d03 = fma(w0, xv3, d03);
                        d13 = fma(w1, xv3, d13);
                        d23 = fma(w2, xv3, d23);
                        d33 = fma(w3, xv3, d33);
                    }
                    h0 >>= 2u32;
                    l0 >>= 2u32;
                    h1 >>= 2u32;
                    l1 >>= 2u32;
                    h2 >>= 2u32;
                    l2 >>= 2u32;
                    h3 >>= 2u32;
                    l3 >>= 2u32;
                }
            }

            let bx0 = 7.5f32 * sx0;
            a00 = fma(s0, d00 - bx0, a00);
            a10 = fma(s1, d10 - bx0, a10);
            a20 = fma(s2, d20 - bx0, a20);
            a30 = fma(s3, d30 - bx0, a30);
            if sub >= 2usize {
                let bx1 = 7.5f32 * sx1;
                a01 = fma(s0, d01 - bx1, a01);
                a11 = fma(s1, d11 - bx1, a11);
                a21 = fma(s2, d21 - bx1, a21);
                a31 = fma(s3, d31 - bx1, a31);
            }
            if sub >= 3usize {
                let bx2 = 7.5f32 * sx2;
                a02 = fma(s0, d02 - bx2, a02);
                a12 = fma(s1, d12 - bx2, a12);
                a22 = fma(s2, d22 - bx2, a22);
                a32 = fma(s3, d32 - bx2, a32);
            }
            if sub == 4usize {
                let bx3 = 7.5f32 * sx3;
                a03 = fma(s0, d03 - bx3, a03);
                a13 = fma(s1, d13 - bx3, a13);
                a23 = fma(s2, d23 - bx3, a23);
                a33 = fma(s3, d33 - bx3, a33);
            }
            b_idx += stride;
        }

        let r00 = plane_sum(a00);
        let r10 = plane_sum(a10);
        let r20 = plane_sum(a20);
        let r30 = plane_sum(a30);
        let r01 = plane_sum(a01);
        let r11 = plane_sum(a11);
        let r21 = plane_sum(a21);
        let r31 = plane_sum(a31);
        let r02 = plane_sum(a02);
        let r12 = plane_sum(a12);
        let r22 = plane_sum(a22);
        let r32 = plane_sum(a32);
        let r03 = plane_sum(a03);
        let r13 = plane_sum(a13);
        let r23 = plane_sum(a23);
        let r33 = plane_sum(a33);

        if lane == 0usize {
            let ob0 = sl0 * h_u + row0;
            slot_out[ob0] = r00;
            if row0 + 1usize < h_u {
                slot_out[ob0 + 1usize] = r10;
            }
            if row0 + 2usize < h_u {
                slot_out[ob0 + 2usize] = r20;
            }
            if row0 + 3usize < h_u {
                slot_out[ob0 + 3usize] = r30;
            }
            if sub >= 2usize {
                let ob1 = sl1 * h_u + row0;
                slot_out[ob1] = r01;
                if row0 + 1usize < h_u {
                    slot_out[ob1 + 1usize] = r11;
                }
                if row0 + 2usize < h_u {
                    slot_out[ob1 + 2usize] = r21;
                }
                if row0 + 3usize < h_u {
                    slot_out[ob1 + 3usize] = r31;
                }
            }
            if sub >= 3usize {
                let ob2 = sl2 * h_u + row0;
                slot_out[ob2] = r02;
                if row0 + 1usize < h_u {
                    slot_out[ob2 + 1usize] = r12;
                }
                if row0 + 2usize < h_u {
                    slot_out[ob2 + 2usize] = r22;
                }
                if row0 + 3usize < h_u {
                    slot_out[ob2 + 3usize] = r32;
                }
            }
            if sub == 4usize {
                let ob3 = sl3 * h_u + row0;
                slot_out[ob3] = r03;
                if row0 + 1usize < h_u {
                    slot_out[ob3 + 1usize] = r13;
                }
                if row0 + 2usize < h_u {
                    slot_out[ob3 + 2usize] = r23;
                }
                if row0 + 3usize < h_u {
                    slot_out[ob3 + 3usize] = r33;
                }
            }
        }
        p0 += 4usize;
    }
}

#[cube]
fn moe_shuffle_fwht32_lane(mut v: f32, lane32: u32) -> f32 {
    let p1 = plane_shuffle_xor(v, 1u32);
    v = select((lane32 & 1u32) != 0u32, p1 - v, v + p1);
    let p2 = plane_shuffle_xor(v, 2u32);
    v = select((lane32 & 2u32) != 0u32, p2 - v, v + p2);
    let p4 = plane_shuffle_xor(v, 4u32);
    v = select((lane32 & 4u32) != 0u32, p4 - v, v + p4);
    let p8 = plane_shuffle_xor(v, 8u32);
    v = select((lane32 & 8u32) != 0u32, p8 - v, v + p8);
    let p16 = plane_shuffle_xor(v, 16u32);
    v = select((lane32 & 16u32) != 0u32, p16 - v, v + p16);
    v * 0.176_776_7_f32
}

/// 16-wave/CU (`29,440 B` LDS -> 2 WGs/CU) `M16 x N64 x K128` Split-K2 hardware WMMA Stage 1 for
/// `U3_TMAC_64` MoE (`64 <= batch <= 300`): 4 waves tile `N=64` x 2 waves split `K=128`, optional fused FWHT-32.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_gate_up_swiglu_oai_u3_tmac_64_wmma_tile16_k128_w256_kernel(
    gate_bp: &[u32],
    gate_sc: &[u32],
    up_bp: &[u32],
    up_sc: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    tile_count: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] fuse_fwht: bool,
    #[comptime] act_kind: u32,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let k_grp = p / 4usize;
    let wn = p % 4usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;

    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 64usize;
    let vec4_k = h_u / 4usize;

    // 29,440 B total LDS (<= 32 KB -> 2 WGs/CU = 16 waves/CU on RDNA 3.5).
    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 132usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 132usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 256usize);
    let mut sh_lut = Shared::<[Vector<f16, Const<4>>]>::new_slice(16usize);

    if tid < 16usize {
        let pos_h = f16::new(0.5f32);
        let neg_h = f16::new(-0.5f32);
        let mut v = Vector::<f16, Const<4>>::empty();
        v.insert(0usize, select((tid & 1usize) != 0usize, pos_h, neg_h));
        v.insert(1usize, select((tid & 2usize) != 0usize, pos_h, neg_h));
        v.insert(2usize, select((tid & 4usize) != 0usize, pos_h, neg_h));
        v.insert(3usize, select((tid & 8usize) != 0usize, pos_h, neg_h));
        sh_lut[tid] = v;
    }
    sync_cube();

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let c_g = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c_u = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    // 32 threads/row x 8 rows/pass x 2 passes = X[16 x 128]
    let xt_in = tid / 32usize;
    let xk_v = tid % 32usize;
    let tx_v0 = xt_in < cnt;
    let x_row0 = if tx_v0 {
        (tile_meta[tm + 2usize + xt_in * 2usize] as usize) * vec4_k
    } else {
        0usize
    };
    let tx_v1 = (xt_in + 8usize) < cnt;
    let x_row1 = if tx_v1 {
        (tile_meta[tm + 2usize + (xt_in + 8usize) * 2usize] as usize) * vec4_k
    } else {
        0usize
    };
    let sh_x0 = xt_in * 132usize + xk_v * 4usize;
    let sh_x1 = (xt_in + 8usize) * 132usize + xk_v * 4usize;

    // 4 threads/row x 64 rows in 1 single pass (32 weights/thread)
    let wr_in = tid / 4usize;
    let w_kh = tid % 4usize;
    let w_blk_sub = w_kh / 2usize;
    let w_half = w_kh % 2usize;
    let g_row = r_base + wr_in;
    let row_valid = g_row < dff_u;
    let rq_idx = g_row / 4usize;
    let sc_sh = ((g_row & 3usize) * 8usize) as u32;
    let row_bp_base = if row_valid {
        bp_base + g_row * bpr * 6usize
    } else {
        0usize
    };
    let row_sc_base = if row_valid {
        sc_base + rq_idx * bpr
    } else {
        0usize
    };
    let w_off = wr_in * 132usize + w_kh * 32usize;
    let two_h = Vector::<f16, Const<4>>::new(f16::new(2.0f32));
    let four_h = Vector::<f16, Const<4>>::new(f16::new(4.0f32));

    let k_base_sub = k_grp * 64usize;
    let w_n_base = (wn * 16usize) * 132usize;

    if !tx_v0 {
        let z = f16::new(0.0f32);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x0 + c] = z;
        }
    }
    if !tx_v1 {
        let z = f16::new(0.0f32);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x1 + c] = z;
        }
    }

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_v_base = blk_base * 16usize + xk_v;
        if tx_v0 {
            let xv = x_rot[x_row0 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x0 + c] = f16::cast_from(xv.extract(c));
            }
        }
        if tx_v1 {
            let xv = x_rot[x_row1 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x1 + c] = f16::cast_from(xv.extract(c));
            }
        }

        let blk_idx = blk_base + w_blk_sub;
        dequant_u3_tmac_64_row32_lut(
            gate_bp,
            gate_sc,
            &mut sh_w,
            &sh_lut,
            row_valid,
            row_bp_base,
            row_sc_base,
            sc_sh,
            bpr,
            blk_idx,
            w_half,
            w_off,
            two_h,
            four_h,
        );
        sync_cube();

        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_base_sub + k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 132usize), 132u32);
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, 64usize * 132usize),
                132u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_g, &c_g);
        }
        sync_cube();

        dequant_u3_tmac_64_row32_lut(
            up_bp,
            up_sc,
            &mut sh_w,
            &sh_lut,
            row_valid,
            row_bp_base,
            row_sc_base,
            sc_sh,
            bpr,
            blk_idx,
            w_half,
            w_off,
            two_h,
            four_h,
        );
        sync_cube();

        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_base_sub + k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 132usize), 132u32);
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, 64usize * 132usize),
                132u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_u, &c_u);
        }
        sync_cube();

        blk_base += 2usize;
    }

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_g,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();
    let p_lo = p * 256usize;
    let p_hi = (p + 4usize) * 256usize;
    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut g2 = 0.0f32;
    let mut g3 = 0.0f32;
    let mut g4 = 0.0f32;
    let mut g5 = 0.0f32;
    let mut g6 = 0.0f32;
    let mut g7 = 0.0f32;
    if k_grp == 0usize {
        g0 = sh_out[p_lo + lane] + sh_out[p_hi + lane];
        g1 = sh_out[p_lo + lane + 32usize] + sh_out[p_hi + lane + 32usize];
        g2 = sh_out[p_lo + lane + 64usize] + sh_out[p_hi + lane + 64usize];
        g3 = sh_out[p_lo + lane + 96usize] + sh_out[p_hi + lane + 96usize];
        g4 = sh_out[p_lo + lane + 128usize] + sh_out[p_hi + lane + 128usize];
        g5 = sh_out[p_lo + lane + 160usize] + sh_out[p_hi + lane + 160usize];
        g6 = sh_out[p_lo + lane + 192usize] + sh_out[p_hi + lane + 192usize];
        g7 = sh_out[p_lo + lane + 224usize] + sh_out[p_hi + lane + 224usize];
    }
    sync_cube();

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_u,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();
    wmma_stage1_tile16_epilogue(
        tile_meta,
        &mut sh_out,
        act_out,
        tm,
        r_base,
        cnt,
        dff_u,
        ku,
        p,
        lane,
        k_grp,
        wn,
        p_lo,
        p_hi,
        g0,
        g1,
        g2,
        g3,
        g4,
        g5,
        g6,
        g7,
        alpha,
        limit,
        fuse_fwht,
        act_kind,
    );
}

/// 16-wave/CU (`29,440 B` LDS -> 2 WGs/CU) `M16 x N64 x K128` Split-K2 hardware WMMA Stage 2 for
/// `U3_TMAC_64` MoE (`64 <= batch <= 300`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_down_u3_tmac_64_wmma_tile16_k128_w256_kernel(
    down_bp: &[u32],
    down_sc: &[u32],
    act_rot: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    tile_count: &[u32],
    slot_out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let k_grp = p / 4usize;
    let wn = p % 4usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;

    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 64usize;
    let vec4_k = dff_u / 4usize;

    // 29,440 B total LDS (<= 32 KB -> 2 WGs/CU = 16 waves/CU on RDNA 3.5).
    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 132usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 132usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 256usize);
    let mut sh_lut = Shared::<[Vector<f16, Const<4>>]>::new_slice(16usize);

    if tid < 16usize {
        let pos_h = f16::new(0.5f32);
        let neg_h = f16::new(-0.5f32);
        let mut v = Vector::<f16, Const<4>>::empty();
        v.insert(0usize, select((tid & 1usize) != 0usize, pos_h, neg_h));
        v.insert(1usize, select((tid & 2usize) != 0usize, pos_h, neg_h));
        v.insert(2usize, select((tid & 4usize) != 0usize, pos_h, neg_h));
        v.insert(3usize, select((tid & 8usize) != 0usize, pos_h, neg_h));
        sh_lut[tid] = v;
    }
    sync_cube();

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let c_mat = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let xt_in = tid / 32usize;
    let xk_v = tid % 32usize;
    let tx_v0 = xt_in < cnt;
    let sl_0 = if tx_v0 {
        ((tile_meta[tm + 2usize + xt_in * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + xt_in * 2usize] as usize))
            * vec4_k
    } else {
        0usize
    };
    let tx_v1 = (xt_in + 8usize) < cnt;
    let sl_1 = if tx_v1 {
        ((tile_meta[tm + 2usize + (xt_in + 8usize) * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + (xt_in + 8usize) * 2usize] as usize))
            * vec4_k
    } else {
        0usize
    };
    let sh_x0 = xt_in * 132usize + xk_v * 4usize;
    let sh_x1 = (xt_in + 8usize) * 132usize + xk_v * 4usize;

    let wr_in = tid / 4usize;
    let w_kh = tid % 4usize;
    let w_blk_sub = w_kh / 2usize;
    let w_half = w_kh % 2usize;
    let g_row = r_base + wr_in;
    let row_valid = g_row < h_u;
    let rq_idx = g_row / 4usize;
    let sc_sh = ((g_row & 3usize) * 8usize) as u32;
    let row_bp_base = if row_valid {
        bp_base + g_row * bpr * 6usize
    } else {
        0usize
    };
    let row_sc_base = if row_valid {
        sc_base + rq_idx * bpr
    } else {
        0usize
    };
    let w_off = wr_in * 132usize + w_kh * 32usize;
    let two_h = Vector::<f16, Const<4>>::new(f16::new(2.0f32));
    let four_h = Vector::<f16, Const<4>>::new(f16::new(4.0f32));

    let k_base_sub = k_grp * 64usize;
    let w_n_base = (wn * 16usize) * 132usize;

    if !tx_v0 {
        let z = f16::new(0.0f32);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x0 + c] = z;
        }
    }
    if !tx_v1 {
        let z = f16::new(0.0f32);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x1 + c] = z;
        }
    }

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_v_base = blk_base * 16usize + xk_v;
        if tx_v0 {
            let xv = act_rot[sl_0 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x0 + c] = f16::cast_from(xv.extract(c));
            }
        }
        if tx_v1 {
            let xv = act_rot[sl_1 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x1 + c] = f16::cast_from(xv.extract(c));
            }
        }

        let blk_idx = blk_base + w_blk_sub;
        dequant_u3_tmac_64_row32_lut(
            down_bp,
            down_sc,
            &mut sh_w,
            &sh_lut,
            row_valid,
            row_bp_base,
            row_sc_base,
            sc_sh,
            bpr,
            blk_idx,
            w_half,
            w_off,
            two_h,
            four_h,
        );
        sync_cube();

        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_base_sub + k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 132usize), 132u32);
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, 64usize * 132usize),
                132u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
        }
        sync_cube();

        blk_base += 2usize;
    }

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();

    if k_grp == 0usize {
        let p_lo = p * 256usize;
        let p_hi = (p + 4usize) * 256usize;
        let out_row_base = r_base + wn * 16usize;
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let lm = idx / 16usize;
            let gr = out_row_base + (idx % 16usize);
            if lm < cnt && gr < h_u {
                let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
                    + (tile_meta[tm + 3usize + lm * 2usize] as usize);
                slot_out[sl * h_u + gr] = sh_out[p_lo + idx] + sh_out[p_hi + idx];
            }
        }
    }
}

/// 16-wave/CU (`29,568 B` LDS -> 2 WGs/CU) `M32 x N64 x K128` hardware WMMA Stage 1 for `U3_TMAC_64` (`batch > 300`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_gate_up_swiglu_oai_u3_tmac_64_wmma_tile32_k128_kernel(
    gate_bp: &[u32],
    gate_sc: &[u32],
    up_bp: &[u32],
    up_sc: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let wm = p / 4usize;
    let wn = p % 4usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;
    let tile = CUBE_POS_Y as usize;

    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 64usize;
    let vec4_k = h_u / 4usize;

    // 29,568 B total LDS (<= 32 KB -> 2 WGs/CU = 16 waves/CU on RDNA 3.5).
    let mut sh_x = Shared::<[f16]>::new_slice(32usize * 132usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 132usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);
    let mut sh_lut = Shared::<[Vector<f16, Const<4>>]>::new_slice(16usize);

    if tid < 16usize {
        let pos_h = f16::new(0.5f32);
        let neg_h = f16::new(-0.5f32);
        let mut v = Vector::<f16, Const<4>>::empty();
        v.insert(0usize, select((tid & 1usize) != 0usize, pos_h, neg_h));
        v.insert(1usize, select((tid & 2usize) != 0usize, pos_h, neg_h));
        v.insert(2usize, select((tid & 4usize) != 0usize, pos_h, neg_h));
        v.insert(3usize, select((tid & 8usize) != 0usize, pos_h, neg_h));
        sh_lut[tid] = v;
    }
    sync_cube();

    let tm = tile * 66usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let c_g = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c_u = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    // 32 threads/row x 8 rows/pass: 2 passes for <=16 tokens, +2 passes for 17..=32.
    let xt_in = tid / 32usize;
    let xk_v = tid % 32usize;

    // 4 threads/row x 64 rows in 1 single pass (32 weights/thread).
    let wr_in = tid / 4usize;
    let w_kh = tid % 4usize;
    let w_blk_sub = w_kh / 2usize;
    let w_half = w_kh % 2usize;
    let g_row = r_base + wr_in;
    let row_valid = g_row < dff_u;
    let rq_idx = g_row / 4usize;
    let sc_sh = ((g_row & 3usize) * 8usize) as u32;
    let row_bp_base = if row_valid {
        bp_base + g_row * bpr * 6usize
    } else {
        0usize
    };
    let row_sc_base = if row_valid {
        sc_base + rq_idx * bpr
    } else {
        0usize
    };
    let w_off = wr_in * 132usize + w_kh * 32usize;
    let two_h = Vector::<f16, Const<4>>::new(f16::new(2.0f32));
    let four_h = Vector::<f16, Const<4>>::new(f16::new(4.0f32));

    let tx_v0 = xt_in < cnt;
    let t_base0 = if tx_v0 {
        (tile_meta[tm + 2usize + xt_in * 2usize] as usize) * vec4_k
    } else {
        0usize
    };
    let tx_v1 = (xt_in + 8usize) < cnt;
    let t_base1 = if tx_v1 {
        (tile_meta[tm + 2usize + (xt_in + 8usize) * 2usize] as usize) * vec4_k
    } else {
        0usize
    };
    let tx_v2 = (xt_in + 16usize) < cnt;
    let t_base2 = if tx_v2 {
        (tile_meta[tm + 2usize + (xt_in + 16usize) * 2usize] as usize) * vec4_k
    } else {
        0usize
    };
    let tx_v3 = (xt_in + 24usize) < cnt;
    let t_base3 = if tx_v3 {
        (tile_meta[tm + 2usize + (xt_in + 24usize) * 2usize] as usize) * vec4_k
    } else {
        0usize
    };
    let sh_x0 = xt_in * 132usize + xk_v * 4usize;
    let sh_x1 = (xt_in + 8usize) * 132usize + xk_v * 4usize;
    let sh_x2 = (xt_in + 16usize) * 132usize + xk_v * 4usize;
    let sh_x3 = (xt_in + 24usize) * 132usize + xk_v * 4usize;

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_v_base = blk_base * 16usize + xk_v;
        if tx_v0 {
            let xv = x_rot[t_base0 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x0 + c] = f16::cast_from(xv.extract(c));
            }
        } else {
            let z = f16::new(0.0f32);
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x0 + c] = z;
            }
        }
        if tx_v1 {
            let xv = x_rot[t_base1 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x1 + c] = f16::cast_from(xv.extract(c));
            }
        } else {
            let z = f16::new(0.0f32);
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x1 + c] = z;
            }
        }
        if cnt > 16usize {
            if tx_v2 {
                let xv = x_rot[t_base2 + x_v_base];
                #[unroll]
                for c in 0..4usize {
                    sh_x[sh_x2 + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_x[sh_x2 + c] = z;
                }
            }
            if tx_v3 {
                let xv = x_rot[t_base3 + x_v_base];
                #[unroll]
                for c in 0..4usize {
                    sh_x[sh_x3 + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_x[sh_x3 + c] = z;
                }
            }
        }

        let blk_idx = blk_base + w_blk_sub;
        dequant_u3_tmac_64_row32_lut(
            gate_bp,
            gate_sc,
            &mut sh_w,
            &sh_lut,
            row_valid,
            row_bp_base,
            row_sc_base,
            sc_sh,
            bpr,
            blk_idx,
            w_half,
            w_off,
            two_h,
            four_h,
        );
        sync_cube();

        if wm == 0usize || cnt > 16usize {
            let x_m_base = (wm * 16usize) * 132usize;
            let w_n_base = (wn * 16usize) * 132usize;
            #[unroll]
            for k_sub in 0..8usize {
                let k_off = k_sub * 16usize;
                cmma::load(
                    &mut a_mat,
                    sh_x.slice(x_m_base + k_off, 32usize * 132usize),
                    132u32,
                );
                cmma::load(
                    &mut b_mat,
                    sh_w.slice(w_n_base + k_off, 64usize * 132usize),
                    132u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_g, &c_g);
            }
        }
        sync_cube();

        dequant_u3_tmac_64_row32_lut(
            up_bp,
            up_sc,
            &mut sh_w,
            &sh_lut,
            row_valid,
            row_bp_base,
            row_sc_base,
            sc_sh,
            bpr,
            blk_idx,
            w_half,
            w_off,
            two_h,
            four_h,
        );
        sync_cube();

        if wm == 0usize || cnt > 16usize {
            let x_m_base = (wm * 16usize) * 132usize;
            let w_n_base = (wn * 16usize) * 132usize;
            #[unroll]
            for k_sub in 0..8usize {
                let k_off = k_sub * 16usize;
                cmma::load(
                    &mut a_mat,
                    sh_x.slice(x_m_base + k_off, 32usize * 132usize),
                    132u32,
                );
                cmma::load(
                    &mut b_mat,
                    sh_w.slice(w_n_base + k_off, 64usize * 132usize),
                    132u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_u, &c_u);
            }
        }
        sync_cube();

        blk_base += 2usize;
    }

    let sh_base = wn * 256usize;
    let out_row_base = r_base + wn * 16usize;

    if wm == 0usize {
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c_g,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        let g0 = sh_out[sh_base + lane];
        let g1 = sh_out[sh_base + lane + 32usize];
        let g2 = sh_out[sh_base + lane + 64usize];
        let g3 = sh_out[sh_base + lane + 96usize];
        let g4 = sh_out[sh_base + lane + 128usize];
        let g5 = sh_out[sh_base + lane + 160usize];
        let g6 = sh_out[sh_base + lane + 192usize];
        let g7 = sh_out[sh_base + lane + 224usize];
        sync_plane();

        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c_u,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();

        write_swiglu_tile_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            sh_base,
            0usize,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            0usize,
            g0,
            alpha,
            limit,
        );
        write_swiglu_tile_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            sh_base,
            0usize,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            1usize,
            g1,
            alpha,
            limit,
        );
        write_swiglu_tile_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            sh_base,
            0usize,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            2usize,
            g2,
            alpha,
            limit,
        );
        write_swiglu_tile_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            sh_base,
            0usize,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            3usize,
            g3,
            alpha,
            limit,
        );
        write_swiglu_tile_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            sh_base,
            0usize,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            4usize,
            g4,
            alpha,
            limit,
        );
        write_swiglu_tile_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            sh_base,
            0usize,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            5usize,
            g5,
            alpha,
            limit,
        );
        write_swiglu_tile_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            sh_base,
            0usize,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            6usize,
            g6,
            alpha,
            limit,
        );
        write_swiglu_tile_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            sh_base,
            0usize,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            7usize,
            g7,
            alpha,
            limit,
        );
    }
    sync_cube();

    if wm == 1usize && cnt > 16usize {
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c_g,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        let g0 = sh_out[sh_base + lane];
        let g1 = sh_out[sh_base + lane + 32usize];
        let g2 = sh_out[sh_base + lane + 64usize];
        let g3 = sh_out[sh_base + lane + 96usize];
        let g4 = sh_out[sh_base + lane + 128usize];
        let g5 = sh_out[sh_base + lane + 160usize];
        let g6 = sh_out[sh_base + lane + 192usize];
        let g7 = sh_out[sh_base + lane + 224usize];
        sync_plane();

        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c_u,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();

        write_swiglu_tile_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            sh_base,
            16usize,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            0usize,
            g0,
            alpha,
            limit,
        );
        write_swiglu_tile_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            sh_base,
            16usize,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            1usize,
            g1,
            alpha,
            limit,
        );
        write_swiglu_tile_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            sh_base,
            16usize,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            2usize,
            g2,
            alpha,
            limit,
        );
        write_swiglu_tile_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            sh_base,
            16usize,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            3usize,
            g3,
            alpha,
            limit,
        );
        write_swiglu_tile_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            sh_base,
            16usize,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            4usize,
            g4,
            alpha,
            limit,
        );
        write_swiglu_tile_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            sh_base,
            16usize,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            5usize,
            g5,
            alpha,
            limit,
        );
        write_swiglu_tile_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            sh_base,
            16usize,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            6usize,
            g6,
            alpha,
            limit,
        );
        write_swiglu_tile_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            sh_base,
            16usize,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            7usize,
            g7,
            alpha,
            limit,
        );
    }
}

/// 16-wave/CU (`29,568 B` LDS -> 2 WGs/CU) `M32 x N64 x K128` hardware WMMA Stage 2 for `U3_TMAC_64` (`batch > 300`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_down_u3_tmac_64_wmma_tile32_k128_kernel(
    down_bp: &[u32],
    down_sc: &[u32],
    act_rot: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    slot_out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let wm = p / 4usize;
    let wn = p % 4usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;
    let tile = CUBE_POS_Y as usize;

    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 64usize;
    let vec4_k = dff_u / 4usize;

    // 29,568 B total LDS (<= 32 KB -> 2 WGs/CU = 16 waves/CU on RDNA 3.5).
    let mut sh_x = Shared::<[f16]>::new_slice(32usize * 132usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 132usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);
    let mut sh_lut = Shared::<[Vector<f16, Const<4>>]>::new_slice(16usize);

    if tid < 16usize {
        let pos_h = f16::new(0.5f32);
        let neg_h = f16::new(-0.5f32);
        let mut v = Vector::<f16, Const<4>>::empty();
        v.insert(0usize, select((tid & 1usize) != 0usize, pos_h, neg_h));
        v.insert(1usize, select((tid & 2usize) != 0usize, pos_h, neg_h));
        v.insert(2usize, select((tid & 4usize) != 0usize, pos_h, neg_h));
        v.insert(3usize, select((tid & 8usize) != 0usize, pos_h, neg_h));
        sh_lut[tid] = v;
    }
    sync_cube();

    let tm = tile * 66usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let c_mat = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let xt_in = tid / 32usize;
    let xk_v = tid % 32usize;

    let wr_in = tid / 4usize;
    let w_kh = tid % 4usize;
    let w_blk_sub = w_kh / 2usize;
    let w_half = w_kh % 2usize;
    let g_row = r_base + wr_in;
    let row_valid = g_row < h_u;
    let rq_idx = g_row / 4usize;
    let sc_sh = ((g_row & 3usize) * 8usize) as u32;
    let row_bp_base = if row_valid {
        bp_base + g_row * bpr * 6usize
    } else {
        0usize
    };
    let row_sc_base = if row_valid {
        sc_base + rq_idx * bpr
    } else {
        0usize
    };
    let w_off = wr_in * 132usize + w_kh * 32usize;
    let two_h = Vector::<f16, Const<4>>::new(f16::new(2.0f32));
    let four_h = Vector::<f16, Const<4>>::new(f16::new(4.0f32));

    let tx_v0 = xt_in < cnt;
    let sl_base0 = if tx_v0 {
        ((tile_meta[tm + 2usize + xt_in * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + xt_in * 2usize] as usize))
            * vec4_k
    } else {
        0usize
    };
    let tx_v1 = (xt_in + 8usize) < cnt;
    let sl_base1 = if tx_v1 {
        ((tile_meta[tm + 2usize + (xt_in + 8usize) * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + (xt_in + 8usize) * 2usize] as usize))
            * vec4_k
    } else {
        0usize
    };
    let tx_v2 = (xt_in + 16usize) < cnt;
    let sl_base2 = if tx_v2 {
        ((tile_meta[tm + 2usize + (xt_in + 16usize) * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + (xt_in + 16usize) * 2usize] as usize))
            * vec4_k
    } else {
        0usize
    };
    let tx_v3 = (xt_in + 24usize) < cnt;
    let sl_base3 = if tx_v3 {
        ((tile_meta[tm + 2usize + (xt_in + 24usize) * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + (xt_in + 24usize) * 2usize] as usize))
            * vec4_k
    } else {
        0usize
    };
    let sh_x0 = xt_in * 132usize + xk_v * 4usize;
    let sh_x1 = (xt_in + 8usize) * 132usize + xk_v * 4usize;
    let sh_x2 = (xt_in + 16usize) * 132usize + xk_v * 4usize;
    let sh_x3 = (xt_in + 24usize) * 132usize + xk_v * 4usize;

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_v_base = blk_base * 16usize + xk_v;
        if tx_v0 {
            let xv = act_rot[sl_base0 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x0 + c] = f16::cast_from(xv.extract(c));
            }
        } else {
            let z = f16::new(0.0f32);
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x0 + c] = z;
            }
        }
        if tx_v1 {
            let xv = act_rot[sl_base1 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x1 + c] = f16::cast_from(xv.extract(c));
            }
        } else {
            let z = f16::new(0.0f32);
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x1 + c] = z;
            }
        }
        if cnt > 16usize {
            if tx_v2 {
                let xv = act_rot[sl_base2 + x_v_base];
                #[unroll]
                for c in 0..4usize {
                    sh_x[sh_x2 + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_x[sh_x2 + c] = z;
                }
            }
            if tx_v3 {
                let xv = act_rot[sl_base3 + x_v_base];
                #[unroll]
                for c in 0..4usize {
                    sh_x[sh_x3 + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_x[sh_x3 + c] = z;
                }
            }
        }

        let blk_idx = blk_base + w_blk_sub;
        dequant_u3_tmac_64_row32_lut(
            down_bp,
            down_sc,
            &mut sh_w,
            &sh_lut,
            row_valid,
            row_bp_base,
            row_sc_base,
            sc_sh,
            bpr,
            blk_idx,
            w_half,
            w_off,
            two_h,
            four_h,
        );
        sync_cube();

        if wm == 0usize || cnt > 16usize {
            let x_m_base = (wm * 16usize) * 132usize;
            let w_n_base = (wn * 16usize) * 132usize;
            #[unroll]
            for k_sub in 0..8usize {
                let k_off = k_sub * 16usize;
                cmma::load(
                    &mut a_mat,
                    sh_x.slice(x_m_base + k_off, 32usize * 132usize),
                    132u32,
                );
                cmma::load(
                    &mut b_mat,
                    sh_w.slice(w_n_base + k_off, 64usize * 132usize),
                    132u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
            }
        }
        sync_cube();

        blk_base += 2usize;
    }

    let sh_base = wn * 256usize;
    let out_row_base = r_base + wn * 16usize;

    if wm == 0usize {
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c_mat,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let lm = idx / 16usize;
            let gr = out_row_base + (idx % 16usize);
            if lm < cnt && gr < h_u {
                let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
                    + (tile_meta[tm + 3usize + lm * 2usize] as usize);
                slot_out[sl * h_u + gr] = sh_out[sh_base + idx];
            }
        }
    }
    sync_cube();

    if wm == 1usize && cnt > 16usize {
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c_mat,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let lm = 16usize + (idx / 16usize);
            let gr = out_row_base + (idx % 16usize);
            if lm < cnt && gr < h_u {
                let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
                    + (tile_meta[tm + 3usize + lm * 2usize] as usize);
                slot_out[sl * h_u + gr] = sh_out[sh_base + idx];
            }
        }
    }
}

/// Minimum batch size for GPU tile16 WMMA MoE weight-reuse (tunable via `DUBU_MOE_WMMA_MIN_BATCH`, default 8).
pub fn moe_wmma_min_batch() -> usize {
    static VAL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("DUBU_MOE_WMMA_MIN_BATCH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(2, 64))
            .unwrap_or(8)
    })
}

/// Zero-drain GPU MoE forward for `U3_TMAC_64` 3D packed experts (`gate`, `up`, `down`) + SwiGLU-OAI.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_u3_tmac_64(
    dev: &UmaDevice,
    gate_bp: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_bp: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_bp: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_scratch: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
) {
    moe_forward_u3_tmac_64_with_scratch(
        dev,
        gate_bp,
        gate_sc,
        up_bp,
        up_sc,
        down_bp,
        down_sc,
        x_rot,
        top_idx,
        top_w,
        act_scratch,
        act_rot_scratch,
        shared_out,
        None,
        out,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn moe_forward_u3_tmac_64_with_scratch(
    dev: &UmaDevice,
    gate_bp: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_bp: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_bp: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_scratch: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
) {
    moe_forward_u3_tmac_64_zero_drain(
        dev,
        gate_bp,
        gate_sc,
        up_bp,
        up_sc,
        down_bp,
        down_sc,
        x_rot,
        top_idx,
        top_w,
        act_scratch,
        act_rot_scratch,
        shared_out,
        slot_scratch,
        None,
        out,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn moe_forward_u3_tmac_64_zero_drain(
    dev: &UmaDevice,
    gate_bp: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_bp: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_bp: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_scratch: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
) {
    assert!(
        h.is_multiple_of(64) && d_ff.is_multiple_of(64),
        "moe_forward_u3_tmac_64 requires h % 64 == 0 and d_ff % 64 == 0"
    );
    let pdim = dev.profile.plane_dim.max(32);
    let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 64) * 6;
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 64);
    let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 64) * 6;
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 64);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };

    let wmma_min = moe_wmma_min_batch();
    let n_slots = batch * k_used;
    if batch >= 2
        && batch < wmma_min
        && n_slots <= 6144
        && dev.profile.plane_dim == 32
        && dev.cube_dim_1d(256) >= 32
    {
        let needed_slots = n_slots * h;
        let owned_slot_out;
        let slot_out = match slot_scratch {
            Some(s) if s.len >= needed_slots => s,
            _ => {
                owned_slot_out = dev.empty_f32(needed_slots);
                &owned_slot_out
            }
        };
        let max_tiles = (n_slots / 16 + 512).min(n_slots).max(1);
        let needed_meta = max_tiles * 34;
        let owned_tm;
        let owned_tc;
        let (tm_buf, tc_buf) = match tile_scratch {
            Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc),
            _ => {
                owned_tm = dev.empty_u32(needed_meta);
                owned_tc = dev.empty_u32(1);
                (&owned_tm, &owned_tc)
            }
        };
        moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);

        let fuse_fwht = d_ff.is_multiple_of(32);
        let cube_dim_s1 = if fuse_fwht { 256 } else { dev.cube_dim_1d(256) };
        let planes_s1 = (cube_dim_s1 / pdim).max(1);
        let cubes_x_s1 = if fuse_fwht {
            d_ff.div_ceil(32) as u32
        } else {
            (d_ff.div_ceil(4) as u32).div_ceil(planes_s1).max(1)
        };
        let s1_dst = if fuse_fwht {
            act_rot_scratch
        } else {
            act_scratch
        };
        unsafe {
            moe_gate_up_u3_tmac_64_sparse_tile16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x_s1, max_tiles as u32, 1),
                CubeDim::new_1d(cube_dim_s1),
                gate_bp.as_arg(),
                gate_sc.as_arg(),
                up_bp.as_arg(),
                up_sc.as_arg(),
                x_rot.as_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                s1_dst.as_arg(),
                d_ff as u32,
                h as u32,
                k_used as u32,
                gu_bp_stride as u32,
                gu_sc_stride as u32,
                alpha,
                limit,
                fuse_fwht,
            );
        }
        dev.record_launch();
        if !fuse_fwht {
            crate::uma_quant_kernels::fwht_rows_block32(
                dev,
                act_scratch,
                act_rot_scratch,
                n_slots * d_ff,
            );
        }

        let cube_dim_s2 = dev.cube_dim_1d(256);
        let planes_s2 = (cube_dim_s2 / pdim).max(1);
        let cubes_x_s2 = (h.div_ceil(4) as u32).div_ceil(planes_s2).max(1);
        unsafe {
            moe_down_u3_tmac_64_sparse_tile16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x_s2, max_tiles as u32, 1),
                CubeDim::new_1d(cube_dim_s2),
                down_bp.as_arg(),
                down_sc.as_arg(),
                act_rot_scratch.as_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                slot_out.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                dn_bp_stride as u32,
                dn_sc_stride as u32,
            );
        }
        dev.record_launch();

        launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
        );
        return;
    }

    if batch >= wmma_min && dev.supports_cmma_f16_f32 && dev.profile.plane_dim == 32 {
        let needed_slots = batch * k_used * h;
        let owned_slot_out;
        let slot_out = match slot_scratch {
            Some(s) if s.len >= needed_slots => s,
            _ => {
                owned_slot_out = dev.empty_f32(needed_slots);
                &owned_slot_out
            }
        };

        if batch * k_used <= 6144
            && h.is_multiple_of(128)
            && d_ff.is_multiple_of(128)
            && x_rot.len.is_multiple_of(4)
            && act_rot_scratch.len.is_multiple_of(4)
        {
            let n_slots = batch * k_used;
            let max_tiles = (n_slots / 16 + 512).min(n_slots).max(1);
            let needed_meta = max_tiles * 34;
            let owned_tm;
            let owned_tc;
            let (tm_buf, tc_buf) = match tile_scratch {
                Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc),
                _ => {
                    owned_tm = dev.empty_u32(needed_meta);
                    owned_tc = dev.empty_u32(1);
                    (&owned_tm, &owned_tc)
                }
            };
            moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);
            unsafe {
                moe_gate_up_swiglu_oai_u3_tmac_64_wmma_tile16_k128_w256_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(d_ff.div_ceil(64) as u32, max_tiles as u32, 1),
                    CubeDim::new_1d(256),
                    gate_bp.as_arg(),
                    gate_sc.as_arg(),
                    up_bp.as_arg(),
                    up_sc.as_arg(),
                    x_rot.as_vec4_arg(),
                    tm_buf.as_arg(),
                    tc_buf.as_arg(),
                    act_rot_scratch.as_arg(),
                    d_ff as u32,
                    h as u32,
                    k_used as u32,
                    gu_bp_stride as u32,
                    gu_sc_stride as u32,
                    alpha,
                    limit,
                    true,
                    1u32,
                );
            }
            dev.record_launch();

            unsafe {
                moe_down_u3_tmac_64_wmma_tile16_k128_w256_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(h.div_ceil(64) as u32, max_tiles as u32, 1),
                    CubeDim::new_1d(256),
                    down_bp.as_arg(),
                    down_sc.as_arg(),
                    act_rot_scratch.as_vec4_arg(),
                    tm_buf.as_arg(),
                    tc_buf.as_arg(),
                    slot_out.as_arg(),
                    h as u32,
                    d_ff as u32,
                    k_used as u32,
                    dn_bp_stride as u32,
                    dn_sc_stride as u32,
                );
            }
            dev.record_launch();

            launch_moe_reduce_slots_with_shared(
                dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
            );
            return;
        }

        if let Ok(tids) = dev.read_u32(top_idx) {
            let n_slots = batch * k_used;
            let mut entries: Vec<(u32, u32, u32)> = Vec::with_capacity(n_slots);
            for (i, &exp_id) in tids.iter().take(n_slots).enumerate() {
                entries.push((exp_id, (i / k_used) as u32, (i % k_used) as u32));
            }
            entries.sort_unstable_by_key(|e| e.0);

            if h.is_multiple_of(128)
                && d_ff.is_multiple_of(128)
                && x_rot.len.is_multiple_of(4)
                && act_rot_scratch.len.is_multiple_of(4)
            {
                let mut tile_meta_32: Vec<u32> = Vec::with_capacity(n_slots * 3);
                let mut tile_meta_16: Vec<u32> = Vec::with_capacity(n_slots * 3);
                let mut i = 0usize;
                while i < entries.len() {
                    let exp = entries[i].0;
                    let mut run_end = i + 1;
                    while run_end < entries.len() && entries[run_end].0 == exp {
                        run_end += 1;
                    }
                    while i < run_end {
                        let rem = run_end - i;
                        if rem > 16 {
                            let cnt = rem.min(32);
                            tile_meta_32.push(exp);
                            tile_meta_32.push(cnt as u32);
                            for j in 0..32usize {
                                if j < cnt {
                                    tile_meta_32.push(entries[i + j].1);
                                    tile_meta_32.push(entries[i + j].2);
                                } else {
                                    tile_meta_32.push(0);
                                    tile_meta_32.push(0);
                                }
                            }
                            i += cnt;
                        } else {
                            let cnt = rem;
                            tile_meta_16.push(exp);
                            tile_meta_16.push(cnt as u32);
                            for j in 0..16usize {
                                if j < cnt {
                                    tile_meta_16.push(entries[i + j].1);
                                    tile_meta_16.push(entries[i + j].2);
                                } else {
                                    tile_meta_16.push(0);
                                    tile_meta_16.push(0);
                                }
                            }
                            i += cnt;
                        }
                    }
                }

                let n_tiles_32 = tile_meta_32.len() / 66;
                let n_tiles_16 = tile_meta_16.len() / 34;
                let g_tiles_32 = (n_tiles_32 > 0).then(|| dev.create_u32(&tile_meta_32));
                let g_tiles_16 = (n_tiles_16 > 0).then(|| dev.create_u32(&tile_meta_16));
                let g_tc_16 = (n_tiles_16 > 0).then(|| dev.create_u32(&[n_tiles_16 as u32]));

                if let Some(gt32) = &g_tiles_32 {
                    unsafe {
                        moe_gate_up_swiglu_oai_u3_tmac_64_wmma_tile32_k128_kernel::launch_unchecked(
                            &dev.client,
                            CubeCount::Static(d_ff.div_ceil(64) as u32, n_tiles_32 as u32, 1),
                            CubeDim::new_1d(256),
                            gate_bp.as_arg(),
                            gate_sc.as_arg(),
                            up_bp.as_arg(),
                            up_sc.as_arg(),
                            x_rot.as_vec4_arg(),
                            gt32.as_arg(),
                            act_scratch.as_arg(),
                            d_ff as u32,
                            h as u32,
                            k_used as u32,
                            gu_bp_stride as u32,
                            gu_sc_stride as u32,
                            alpha,
                            limit,
                        );
                    }
                    dev.record_launch();
                }
                if let (Some(gt16), Some(gtc16)) = (&g_tiles_16, &g_tc_16) {
                    unsafe {
                        moe_gate_up_swiglu_oai_u3_tmac_64_wmma_tile16_k128_w256_kernel::launch_unchecked(
                            &dev.client,
                            CubeCount::Static(d_ff.div_ceil(64) as u32, n_tiles_16 as u32, 1),
                            CubeDim::new_1d(256),
                            gate_bp.as_arg(),
                            gate_sc.as_arg(),
                            up_bp.as_arg(),
                            up_sc.as_arg(),
                            x_rot.as_vec4_arg(),
                            gt16.as_arg(),
                            gtc16.as_arg(),
                            act_scratch.as_arg(),
                            d_ff as u32,
                            h as u32,
                            k_used as u32,
                            gu_bp_stride as u32,
                            gu_sc_stride as u32,
                            alpha,
                            limit,
                            false,
                            1u32,
                        );
                    }
                    dev.record_launch();
                }

                crate::uma_quant_kernels::fwht_rows_block32(
                    dev,
                    act_scratch,
                    act_rot_scratch,
                    batch * k_used * d_ff,
                );

                if let Some(gt32) = &g_tiles_32 {
                    unsafe {
                        moe_down_u3_tmac_64_wmma_tile32_k128_kernel::launch_unchecked(
                            &dev.client,
                            CubeCount::Static(h.div_ceil(64) as u32, n_tiles_32 as u32, 1),
                            CubeDim::new_1d(256),
                            down_bp.as_arg(),
                            down_sc.as_arg(),
                            act_rot_scratch.as_vec4_arg(),
                            gt32.as_arg(),
                            slot_out.as_arg(),
                            h as u32,
                            d_ff as u32,
                            k_used as u32,
                            dn_bp_stride as u32,
                            dn_sc_stride as u32,
                        );
                    }
                    dev.record_launch();
                }
                if let (Some(gt16), Some(gtc16)) = (&g_tiles_16, &g_tc_16) {
                    unsafe {
                        moe_down_u3_tmac_64_wmma_tile16_k128_w256_kernel::launch_unchecked(
                            &dev.client,
                            CubeCount::Static(h.div_ceil(64) as u32, n_tiles_16 as u32, 1),
                            CubeDim::new_1d(256),
                            down_bp.as_arg(),
                            down_sc.as_arg(),
                            act_rot_scratch.as_vec4_arg(),
                            gt16.as_arg(),
                            gtc16.as_arg(),
                            slot_out.as_arg(),
                            h as u32,
                            d_ff as u32,
                            k_used as u32,
                            dn_bp_stride as u32,
                            dn_sc_stride as u32,
                        );
                    }
                    dev.record_launch();
                }
            } else {
                let mut tile_meta: Vec<u32> = Vec::with_capacity(n_slots * 4);
                let mut i = 0usize;
                while i < entries.len() {
                    let exp = entries[i].0;
                    let mut end = i + 1;
                    while end < entries.len() && entries[end].0 == exp && (end - i) < 16 {
                        end += 1;
                    }
                    let cnt = (end - i) as u32;
                    tile_meta.push(exp);
                    tile_meta.push(cnt);
                    for j in 0..16usize {
                        if i + j < end {
                            tile_meta.push(entries[i + j].1);
                            tile_meta.push(entries[i + j].2);
                        } else {
                            tile_meta.push(0);
                            tile_meta.push(0);
                        }
                    }
                    i = end;
                }
                let n_tiles = tile_meta.len() / 34;
                let g_tiles = dev.create_u32(&tile_meta);
                unsafe {
                    moe_gate_up_swiglu_oai_u3_tmac_64_wmma_tile16_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static(d_ff.div_ceil(64) as u32, n_tiles as u32, 1),
                        CubeDim::new_1d(128),
                        gate_bp.as_arg(),
                        gate_sc.as_arg(),
                        up_bp.as_arg(),
                        up_sc.as_arg(),
                        x_rot.as_arg(),
                        g_tiles.as_arg(),
                        act_scratch.as_arg(),
                        d_ff as u32,
                        h as u32,
                        k_used as u32,
                        gu_bp_stride as u32,
                        gu_sc_stride as u32,
                        alpha,
                        limit,
                    );
                }
                dev.record_launch();

                crate::uma_quant_kernels::fwht_rows_block32(
                    dev,
                    act_scratch,
                    act_rot_scratch,
                    batch * k_used * d_ff,
                );

                unsafe {
                    moe_down_u3_tmac_64_wmma_tile16_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static(h.div_ceil(64) as u32, n_tiles as u32, 1),
                        CubeDim::new_1d(128),
                        down_bp.as_arg(),
                        down_sc.as_arg(),
                        act_rot_scratch.as_arg(),
                        g_tiles.as_arg(),
                        slot_out.as_arg(),
                        h as u32,
                        d_ff as u32,
                        k_used as u32,
                        dn_bp_stride as u32,
                        dn_sc_stride as u32,
                    );
                }
                dev.record_launch();
            }

            launch_moe_reduce_slots_with_shared(
                dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
            );
            return;
        }
    }

    let fuse_fwht = pdim == 32 && d_ff.is_multiple_of(32);
    let gu_planes = if fuse_fwht { 8u32 } else { 4u32 };
    let gu_cubes_x = if fuse_fwht {
        d_ff.div_ceil(32) as u32
    } else {
        d_ff.div_ceil(4).div_ceil(4) as u32
    };
    let s1_out = if fuse_fwht {
        act_rot_scratch
    } else {
        act_scratch
    };
    unsafe {
        moe_gate_up_swiglu_oai_u3_tmac_64_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(gu_cubes_x, k_used as u32, batch as u32),
            CubeDim::new_1d(pdim * gu_planes),
            gate_bp.as_arg(),
            gate_sc.as_arg(),
            up_bp.as_arg(),
            up_sc.as_arg(),
            x_rot.as_arg(),
            top_idx.as_arg(),
            s1_out.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            gu_bp_stride as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            1u32,
            fuse_fwht,
        );
    }
    dev.record_launch();

    if !fuse_fwht {
        crate::uma_quant_kernels::fwht_rows_block32(
            dev,
            act_scratch,
            act_rot_scratch,
            batch * k_used * d_ff,
        );
    }

    unsafe {
        moe_down_weighted_u3_tmac_64_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(4).div_ceil(4) as u32, batch as u32, 1),
            CubeDim::new_1d(pdim * 4),
            down_bp.as_arg(),
            down_sc.as_arg(),
            act_rot_scratch.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_bp_stride as u32,
            dn_sc_stride as u32,
            has_shared,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u3_tmac_64_ex(
    dev: &UmaDevice,
    gate_bp: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_bp: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    act_scratch: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
    fuse_fwht: bool,
) {
    moe_stage1_u3_tmac_64_act(
        dev,
        gate_bp,
        gate_sc,
        up_bp,
        up_sc,
        x_rot,
        top_idx,
        tile_scratch,
        act_scratch,
        if fuse_fwht { Some(act_scratch) } else { None },
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        if use_oai { 1 } else { 0 },
    );
}

/// Returns `true` when Wave32 hardware WMMA `tile16` (`M16 x N64 x K128`) can run on `dev`.
pub fn moe_wmma_tile16_eligible(
    dev: &UmaDevice,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    vec4_buf_len: usize,
) -> bool {
    batch >= moe_wmma_min_batch()
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && batch * k_used <= 6144
        && h.is_multiple_of(128)
        && d_ff.is_multiple_of(128)
        && vec4_buf_len.is_multiple_of(4)
}

#[allow(clippy::too_many_arguments)]
fn prepare_tile16_scratch_and_build<'a>(
    dev: &'a UmaDevice,
    top_idx: &GpuBuffer,
    tile_scratch: Option<(&'a GpuBuffer, &'a GpuBuffer)>,
    tiles_prebuilt: bool,
    n_slots: usize,
    k_used: usize,
    owned_tm: &'a mut Option<GpuBuffer>,
    owned_tc: &'a mut Option<GpuBuffer>,
) -> (&'a GpuBuffer, &'a GpuBuffer, usize) {
    let max_tiles = (n_slots / 16 + 512).min(n_slots).max(1);
    let needed_meta = max_tiles * 34;
    let (tm_buf, tc_buf, build_now) = match tile_scratch {
        Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc, !tiles_prebuilt),
        _ => {
            *owned_tm = Some(dev.empty_u32(needed_meta));
            *owned_tc = Some(dev.empty_u32(1));
            (
                owned_tm.as_ref().expect("allocated tile_meta"),
                owned_tc.as_ref().expect("allocated tile_count"),
                true,
            )
        }
    };
    if build_now {
        moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);
    }
    (tm_buf, tc_buf, max_tiles)
}

/// Stage 1 for `U3_TMAC_64` MoE with selectable activation (`0`=SwiGLU, `1`=SwiGLU-OAI, `2`=SiTU).
/// When `act_rot_scratch` is `Some(rot)`, writes FWHT-32 rotated activations into `rot` (fusing
/// when supported or applying `fwht_rows_block32` after Stage 1).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u3_tmac_64_act(
    dev: &UmaDevice,
    gate_bp: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_bp: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    act_scratch: &GpuBuffer,
    act_rot_scratch: Option<&GpuBuffer>,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    p0: f32,
    p1: f32,
    act_kind: u32,
) {
    assert!(
        h.is_multiple_of(64) && d_ff.is_multiple_of(64),
        "moe_stage1_u3_tmac_64 requires h % 64 == 0 and d_ff % 64 == 0"
    );
    let pdim = dev.profile.plane_dim.max(32);
    let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 64) * 6;
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 64);
    let n_slots = batch * k_used;
    let want_fwht = act_rot_scratch.is_some();
    if moe_wmma_tile16_eligible(dev, batch, h, d_ff, k_used, x_rot.len)
        && (1..=3).contains(&act_kind)
    {
        let mut owned_tm = None;
        let mut owned_tc = None;
        let (tm_buf, tc_buf, max_tiles) = prepare_tile16_scratch_and_build(
            dev,
            top_idx,
            tile_scratch,
            false,
            n_slots,
            k_used,
            &mut owned_tm,
            &mut owned_tc,
        );
        let dst = act_rot_scratch.unwrap_or(act_scratch);
        unsafe {
            moe_gate_up_swiglu_oai_u3_tmac_64_wmma_tile16_k128_w256_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(d_ff.div_ceil(64) as u32, max_tiles as u32, 1),
                CubeDim::new_1d(256),
                gate_bp.as_arg(),
                gate_sc.as_arg(),
                up_bp.as_arg(),
                up_sc.as_arg(),
                x_rot.as_vec4_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                dst.as_arg(),
                d_ff as u32,
                h as u32,
                k_used as u32,
                gu_bp_stride as u32,
                gu_sc_stride as u32,
                p0,
                p1,
                want_fwht,
                act_kind,
            );
        }
        dev.record_launch();
        return;
    }
    let do_fuse = want_fwht && pdim == 32 && d_ff.is_multiple_of(32);
    let dst = if do_fuse {
        act_rot_scratch.unwrap()
    } else {
        act_scratch
    };
    let gu_planes = if do_fuse { 8u32 } else { 4u32 };
    let gu_cubes_x = if do_fuse {
        d_ff.div_ceil(32) as u32
    } else {
        d_ff.div_ceil(4).div_ceil(4) as u32
    };
    unsafe {
        moe_gate_up_swiglu_oai_u3_tmac_64_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(gu_cubes_x, k_used as u32, batch as u32),
            CubeDim::new_1d(pdim * gu_planes),
            gate_bp.as_arg(),
            gate_sc.as_arg(),
            up_bp.as_arg(),
            up_sc.as_arg(),
            x_rot.as_arg(),
            top_idx.as_arg(),
            dst.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            gu_bp_stride as u32,
            gu_sc_stride as u32,
            p0,
            p1,
            act_kind,
            do_fuse,
        );
    }
    dev.record_launch();
    if let Some(rot) = act_rot_scratch
        && !do_fuse
        && !std::ptr::eq(act_scratch, rot)
    {
        crate::uma_quant_kernels::fwht_rows_block32(dev, act_scratch, rot, batch * k_used * d_ff);
    }
}

/// Stage 1 for `U3_TMAC_64` MoE supporting both standard SwiGLU (`use_oai=false`) and SwiGLU-OAI (`use_oai=true`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u3_tmac_64(
    dev: &UmaDevice,
    gate_bp: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_bp: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_scratch: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
) {
    moe_stage1_u3_tmac_64_ex(
        dev,
        gate_bp,
        gate_sc,
        up_bp,
        up_sc,
        x_rot,
        top_idx,
        None,
        act_scratch,
        batch,
        h,
        d_ff,
        k_used,
        use_oai,
        alpha,
        limit,
        false,
    );
}

/// Stage 2 for `U3_TMAC_64` MoE with optional scratch buffers and Wave32 WMMA `tile16` dispatch.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_u3_tmac_64_ex(
    dev: &UmaDevice,
    down_bp: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    tiles_prebuilt: bool,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    assert!(
        h.is_multiple_of(64) && d_ff.is_multiple_of(64),
        "moe_stage2_u3_tmac_64 requires h % 64 == 0 and d_ff % 64 == 0"
    );
    let pdim = dev.profile.plane_dim.max(32);
    let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 64) * 6;
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 64);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let n_slots = batch * k_used;
    if moe_wmma_tile16_eligible(dev, batch, h, d_ff, k_used, act_rot_scratch.len) {
        let needed_slots = n_slots * h;
        let owned_slot_out;
        let slot_out = match slot_scratch {
            Some(s) if s.len >= needed_slots => s,
            _ => {
                owned_slot_out = dev.empty_f32(needed_slots);
                &owned_slot_out
            }
        };
        let mut owned_tm = None;
        let mut owned_tc = None;
        let (tm_buf, tc_buf, max_tiles) = prepare_tile16_scratch_and_build(
            dev,
            top_idx,
            tile_scratch,
            tiles_prebuilt,
            n_slots,
            k_used,
            &mut owned_tm,
            &mut owned_tc,
        );
        unsafe {
            moe_down_u3_tmac_64_wmma_tile16_k128_w256_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h.div_ceil(64) as u32, max_tiles as u32, 1),
                CubeDim::new_1d(256),
                down_bp.as_arg(),
                down_sc.as_arg(),
                act_rot_scratch.as_vec4_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                slot_out.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                dn_bp_stride as u32,
                dn_sc_stride as u32,
            );
        }
        dev.record_launch();
        launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
        );
        return;
    }
    unsafe {
        moe_down_weighted_u3_tmac_64_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(4).div_ceil(4) as u32, batch as u32, 1),
            CubeDim::new_1d(pdim * 4),
            down_bp.as_arg(),
            down_sc.as_arg(),
            act_rot_scratch.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_bp_stride as u32,
            dn_sc_stride as u32,
            has_shared,
        );
    }
    dev.record_launch();
}

/// Stage 2 for `U3_TMAC_64` MoE: weighted `down` accumulation from FWHT-rotated `act_rot_scratch`.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_u3_tmac_64(
    dev: &UmaDevice,
    down_bp: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    moe_stage2_u3_tmac_64_ex(
        dev,
        down_bp,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        None,
        None,
        false,
        out,
        batch,
        h,
        d_ff,
        k_used,
    );
}

/// Fused Stage 1 for `U_PROG24` (4.25 bpw) MoE: 4 rows per subgroup with factored `7.5 * sum_x`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_gate_up_swiglu_uprog24_kernel(
    gate_hi: &[u32],
    gate_lo: &[u32],
    gate_sc: &[u32],
    up_hi: &[u32],
    up_lo: &[u32],
    up_sc: &[u32],
    x_rot: &[f32],
    top_idx: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
) {
    let rq = CUBE_POS_X as usize;
    let slot = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 32usize;
    let row0 = rq * 4usize;
    if row0 >= dff_u {
        terminate!();
    }

    let exp_id = top_idx[t * ku + slot] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);
    let x_base = t * h_u;

    let r0_off = row0 * bpr * 2usize;
    let r1_off = (row0 + 1usize) * bpr * 2usize;
    let r2_off = (row0 + 2usize) * bpr * 2usize;
    let r3_off = (row0 + 3usize) * bpr * 2usize;

    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut g2 = 0.0f32;
    let mut g3 = 0.0f32;
    let mut u0 = 0.0f32;
    let mut u1 = 0.0f32;
    let mut u2 = 0.0f32;
    let mut u3 = 0.0f32;

    let mut b_idx = lane;
    while b_idx < bpr {
        let g_sp = gate_sc[sc_base + rq * bpr + b_idx];
        let u_sp = up_sc[sc_base + rq * bpr + b_idx];
        let gs0 = unpack_ue5m3(g_sp);
        let gs1 = unpack_ue5m3(g_sp >> 8u32);
        let gs2 = unpack_ue5m3(g_sp >> 16u32);
        let gs3 = unpack_ue5m3(g_sp >> 24u32);
        let us0 = unpack_ue5m3(u_sp);
        let us1 = unpack_ue5m3(u_sp >> 8u32);
        let us2 = unpack_ue5m3(u_sp >> 16u32);
        let us3 = unpack_ue5m3(u_sp >> 24u32);

        let mut dg0 = 0.0f32;
        let mut dg1 = 0.0f32;
        let mut dg2 = 0.0f32;
        let mut dg3 = 0.0f32;
        let mut du0 = 0.0f32;
        let mut du1 = 0.0f32;
        let mut du2 = 0.0f32;
        let mut du3 = 0.0f32;
        let mut sum_x = 0.0f32;

        #[unroll]
        for half in 0..2usize {
            let bp_off = b_idx * 2usize + half;
            let gh0 = gate_hi[bp_base + r0_off + bp_off];
            let gl0 = gate_lo[bp_base + r0_off + bp_off];
            let gh1 = gate_hi[bp_base + r1_off + bp_off];
            let gl1 = gate_lo[bp_base + r1_off + bp_off];
            let gh2 = gate_hi[bp_base + r2_off + bp_off];
            let gl2 = gate_lo[bp_base + r2_off + bp_off];
            let gh3 = gate_hi[bp_base + r3_off + bp_off];
            let gl3 = gate_lo[bp_base + r3_off + bp_off];

            let uh0 = up_hi[bp_base + r0_off + bp_off];
            let ul0 = up_lo[bp_base + r0_off + bp_off];
            let uh1 = up_hi[bp_base + r1_off + bp_off];
            let ul1 = up_lo[bp_base + r1_off + bp_off];
            let uh2 = up_hi[bp_base + r2_off + bp_off];
            let ul2 = up_lo[bp_base + r2_off + bp_off];
            let uh3 = up_hi[bp_base + r3_off + bp_off];
            let ul3 = up_lo[bp_base + r3_off + bp_off];

            let k_base = x_base + b_idx * 32usize + half * 16usize;
            for i in 0..16usize {
                let sh = (i * 2usize) as u32;
                let xv = x_rot[k_base + i];
                sum_x += xv;

                dg0 += f32::cast_from((((gh0 >> sh) & 3u32) << 2u32) | ((gl0 >> sh) & 3u32)) * xv;
                dg1 += f32::cast_from((((gh1 >> sh) & 3u32) << 2u32) | ((gl1 >> sh) & 3u32)) * xv;
                dg2 += f32::cast_from((((gh2 >> sh) & 3u32) << 2u32) | ((gl2 >> sh) & 3u32)) * xv;
                dg3 += f32::cast_from((((gh3 >> sh) & 3u32) << 2u32) | ((gl3 >> sh) & 3u32)) * xv;

                du0 += f32::cast_from((((uh0 >> sh) & 3u32) << 2u32) | ((ul0 >> sh) & 3u32)) * xv;
                du1 += f32::cast_from((((uh1 >> sh) & 3u32) << 2u32) | ((ul1 >> sh) & 3u32)) * xv;
                du2 += f32::cast_from((((uh2 >> sh) & 3u32) << 2u32) | ((ul2 >> sh) & 3u32)) * xv;
                du3 += f32::cast_from((((uh3 >> sh) & 3u32) << 2u32) | ((ul3 >> sh) & 3u32)) * xv;
            }
        }
        let x_bias = 7.5f32 * sum_x;
        g0 += gs0 * (dg0 - x_bias);
        g1 += gs1 * (dg1 - x_bias);
        g2 += gs2 * (dg2 - x_bias);
        g3 += gs3 * (dg3 - x_bias);
        u0 += us0 * (du0 - x_bias);
        u1 += us1 * (du1 - x_bias);
        u2 += us2 * (du2 - x_bias);
        u3 += us3 * (du3 - x_bias);
        b_idx += stride;
    }

    let sg0 = plane_sum(g0);
    let sg1 = plane_sum(g1);
    let sg2 = plane_sum(g2);
    let sg3 = plane_sum(g3);
    let su0 = plane_sum(u0);
    let su1 = plane_sum(u1);
    let su2 = plane_sum(u2);
    let su3 = plane_sum(u3);
    if UNIT_POS_PLANE == 0u32 {
        let out_base = (t * ku + slot) * dff_u + row0;
        if row0 < dff_u {
            act_out[out_base] = moe_act_val(sg0, su0, alpha, limit, act_kind);
        }
        if row0 + 1usize < dff_u {
            act_out[out_base + 1usize] = moe_act_val(sg1, su1, alpha, limit, act_kind);
        }
        if row0 + 2usize < dff_u {
            act_out[out_base + 2usize] = moe_act_val(sg2, su2, alpha, limit, act_kind);
        }
        if row0 + 3usize < dff_u {
            act_out[out_base + 3usize] = moe_act_val(sg3, su3, alpha, limit, act_kind);
        }
    }
}

/// Fused Stage 2 for `U_PROG24` (4.25 bpw) MoE: weighted `down` sum across active `k_used` experts.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_down_weighted_uprog24_kernel(
    down_hi: &[u32],
    down_lo: &[u32],
    down_sc: &[u32],
    act_rot: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
    #[comptime] has_shared: bool,
) {
    let rq = CUBE_POS_X as usize;
    let t = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let h_u = h as usize;
    let row0 = rq * 4usize;
    if row0 >= h_u {
        terminate!();
    }

    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 32usize;

    let r0_off = row0 * bpr * 2usize;
    let r1_off = (row0 + 1usize) * bpr * 2usize;
    let r2_off = (row0 + 2usize) * bpr * 2usize;
    let r3_off = (row0 + 3usize) * bpr * 2usize;

    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;
    let mut total2 = 0.0f32;
    let mut total3 = 0.0f32;

    let total_blocks = ku * bpr;
    let mut idx = lane;
    while idx < total_blocks {
        let slot = idx / bpr;
        let w_exp = top_w[t * ku + slot];
        if w_exp > 0.0f32 {
            let b_idx = idx - slot * bpr;
            let exp_id = top_idx[t * ku + slot] as usize;
            let bp_base = exp_id * (bp_exp_stride as usize);
            let sc_base = exp_id * (sc_exp_stride as usize);
            let a_base = (t * ku + slot) * dff_u;

            let sp = down_sc[sc_base + rq * bpr + b_idx];
            let ws0 = w_exp * unpack_ue5m3(sp);
            let ws1 = w_exp * unpack_ue5m3(sp >> 8u32);
            let ws2 = w_exp * unpack_ue5m3(sp >> 16u32);
            let ws3 = w_exp * unpack_ue5m3(sp >> 24u32);

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let bp_off = b_idx * 2usize + half;
                let h0 = down_hi[bp_base + r0_off + bp_off];
                let l0 = down_lo[bp_base + r0_off + bp_off];
                let h1 = down_hi[bp_base + r1_off + bp_off];
                let l1 = down_lo[bp_base + r1_off + bp_off];
                let h2 = down_hi[bp_base + r2_off + bp_off];
                let l2 = down_lo[bp_base + r2_off + bp_off];
                let h3 = down_hi[bp_base + r3_off + bp_off];
                let l3 = down_lo[bp_base + r3_off + bp_off];

                let k_base = a_base + b_idx * 32usize + half * 16usize;
                for i in 0..16usize {
                    let sh = (i * 2usize) as u32;
                    let xv = act_rot[k_base + i];
                    sum_x += xv;
                    d0 += f32::cast_from((((h0 >> sh) & 3u32) << 2u32) | ((l0 >> sh) & 3u32)) * xv;
                    d1 += f32::cast_from((((h1 >> sh) & 3u32) << 2u32) | ((l1 >> sh) & 3u32)) * xv;
                    d2 += f32::cast_from((((h2 >> sh) & 3u32) << 2u32) | ((l2 >> sh) & 3u32)) * xv;
                    d3 += f32::cast_from((((h3 >> sh) & 3u32) << 2u32) | ((l3 >> sh) & 3u32)) * xv;
                }
            }
            let x_bias = 7.5f32 * sum_x;
            total0 += ws0 * (d0 - x_bias);
            total1 += ws1 * (d1 - x_bias);
            total2 += ws2 * (d2 - x_bias);
            total3 += ws3 * (d3 - x_bias);
        }
        idx += stride;
    }

    let r0 = plane_sum(total0);
    let r1 = plane_sum(total1);
    let r2 = plane_sum(total2);
    let r3 = plane_sum(total3);
    if UNIT_POS_PLANE == 0u32 {
        let out_off = t * h_u + row0;
        if row0 < h_u {
            out[out_off] = if has_shared {
                r0 + shared_out[out_off]
            } else {
                r0
            };
        }
        if row0 + 1usize < h_u {
            out[out_off + 1usize] = if has_shared {
                r1 + shared_out[out_off + 1usize]
            } else {
                r1
            };
        }
        if row0 + 2usize < h_u {
            out[out_off + 2usize] = if has_shared {
                r2 + shared_out[out_off + 2usize]
            } else {
                r2
            };
        }
        if row0 + 3usize < h_u {
            out[out_off + 3usize] = if has_shared {
                r3 + shared_out[out_off + 3usize]
            } else {
                r3
            };
        }
    }
}

#[cube]
fn uprog24_draft_dot4(hh: u32, xf0: f32, xf1: f32, xf2: f32, xf3: f32, acc: f32) -> f32 {
    fma(
        f32::cast_from((hh >> 6u32) & 3u32),
        xf3,
        fma(
            f32::cast_from((hh >> 4u32) & 3u32),
            xf2,
            fma(
                f32::cast_from((hh >> 2u32) & 3u32),
                xf1,
                fma(f32::cast_from(hh & 3u32), xf0, acc),
            ),
        ),
    )
}

/// GPU tile-16 builder supporting up to `MAX_EXPERTS_GPU` (512) experts (used by Qwen4 256-expert tiled MoE).
#[allow(clippy::manual_div_ceil)]
#[cube(launch_unchecked)]
fn moe_build_tiles16_any_gpu_kernel(
    top_idx: &[u32],
    tile_meta: &mut [u32],
    tile_count: &mut [u32],
    n_slots: u32,
    k_used: u32,
    n_experts: u32,
) {
    let tid = UNIT_POS_X as usize;
    let ns = n_slots as usize;
    let ku = k_used as usize;
    let n_exp = n_experts as usize;

    let mut sh_top = Shared::<[u32]>::new_slice(6144usize);
    let mut sh_cnt = Shared::<[u32]>::new_slice(MAX_EXPERTS_GPU);
    let mut sh_off = Shared::<[u32]>::new_slice(MAX_EXPERTS_GPU);

    let mut li = tid;
    while li < ns {
        sh_top[li] = top_idx[li];
        li += 256usize;
    }
    sync_cube();

    let mut e = tid;
    while e < n_exp {
        let exp_u = e as u32;
        let mut cnt = 0usize;
        for i in 0..ns {
            if sh_top[i] == exp_u {
                cnt += 1usize;
            }
        }
        sh_cnt[e] = ((cnt + 15usize) / 16usize) as u32;
        e += 256usize;
    }
    sync_cube();

    if tid == 0usize {
        let mut acc = 0u32;
        for ex in 0..n_exp {
            sh_off[ex] = acc;
            acc += sh_cnt[ex];
        }
        tile_count[0] = acc;
    }
    sync_cube();

    let mut ew = tid;
    while ew < n_exp {
        let n_tiles_e = sh_cnt[ew] as usize;
        if n_tiles_e > 0usize {
            let exp_u = ew as u32;
            let mut cnt = 0usize;
            for i in 0..ns {
                if sh_top[i] == exp_u {
                    cnt += 1usize;
                }
            }
            let base_tile = sh_off[ew] as usize;
            let mut seen = 0usize;
            for i in 0..ns {
                if sh_top[i] == exp_u {
                    let tile_idx = base_tile + (seen / 16usize);
                    let pos = seen % 16usize;
                    let tm = tile_idx * 34usize;
                    if pos == 0usize {
                        let rem = cnt - seen;
                        let tcnt = if rem >= 16usize { 16u32 } else { rem as u32 };
                        tile_meta[tm] = exp_u;
                        tile_meta[tm + 1usize] = tcnt;
                    }
                    tile_meta[tm + 2usize + pos * 2usize] = (i / ku) as u32;
                    tile_meta[tm + 3usize + pos * 2usize] = (i % ku) as u32;
                    seen += 1usize;
                }
            }
        }
        ew += 256usize;
    }
}

/// Token-grouped (`M <= 16` per expert tile) non-WMMA Stage 1 for `U_PROG24` MoE (`CubeDim = 128`, 8 Wave16s x 2 rows).
/// Reuses `gate_hi/lo/sc` and `up_hi/lo/sc` `vec2` loads across up to 4 active tokens per inner pass.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_gate_up_swiglu_uprog24_tiled_vec2_kernel(
    gate_hi: &[Vector<u32, Const<2>>],
    gate_lo: &[Vector<u32, Const<2>>],
    gate_sc: &[u32],
    up_hi: &[Vector<u32, Const<2>>],
    up_lo: &[Vector<u32, Const<2>>],
    up_sc: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    tile_count: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride_v2: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let lane = tid % 16usize;
    let wave = tid / 16usize;
    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 32usize;
    let vec4_h = h_u / 4usize;

    let row0 = (CUBE_POS_X as usize) * 16usize + wave * 2usize;
    if row0 >= dff_u {
        terminate!();
    }
    let row1 = row0 + 1usize;
    let has_r1 = row1 < dff_u;
    let rq = row0 / 4usize;
    let sc_sh0 = ((row0 % 4usize) * 8usize) as u32;
    let sc_sh1 = sc_sh0 + 8u32;

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride_v2 as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let r0_off = row0 * bpr;
    let r1_off = if has_r1 { row1 * bpr } else { r0_off };

    let mut t_off = 0usize;
    while t_off < cnt {
        let tok0 = tile_meta[tm + 2usize + t_off * 2usize] as usize;
        let sl0 = tile_meta[tm + 3usize + t_off * 2usize] as usize;
        let has1 = t_off + 1usize < cnt;
        let has2 = t_off + 2usize < cnt;
        let has3 = t_off + 3usize < cnt;
        let tok1 = if has1 {
            tile_meta[tm + 2usize + (t_off + 1usize) * 2usize] as usize
        } else {
            tok0
        };
        let sl1 = if has1 {
            tile_meta[tm + 3usize + (t_off + 1usize) * 2usize] as usize
        } else {
            sl0
        };
        let tok2 = if has2 {
            tile_meta[tm + 2usize + (t_off + 2usize) * 2usize] as usize
        } else {
            tok0
        };
        let sl2 = if has2 {
            tile_meta[tm + 3usize + (t_off + 2usize) * 2usize] as usize
        } else {
            sl0
        };
        let tok3 = if has3 {
            tile_meta[tm + 2usize + (t_off + 3usize) * 2usize] as usize
        } else {
            tok0
        };
        let sl3 = if has3 {
            tile_meta[tm + 3usize + (t_off + 3usize) * 2usize] as usize
        } else {
            sl0
        };

        let xb0_base = tok0 * vec4_h;
        let xb1_base = tok1 * vec4_h;
        let xb2_base = tok2 * vec4_h;
        let xb3_base = tok3 * vec4_h;

        let mut g0_0 = 0.0f32;
        let mut g0_1 = 0.0f32;
        let mut g0_2 = 0.0f32;
        let mut g0_3 = 0.0f32;
        let mut g1_0 = 0.0f32;
        let mut g1_1 = 0.0f32;
        let mut g1_2 = 0.0f32;
        let mut g1_3 = 0.0f32;

        let mut u0_0 = 0.0f32;
        let mut u0_1 = 0.0f32;
        let mut u0_2 = 0.0f32;
        let mut u0_3 = 0.0f32;
        let mut u1_0 = 0.0f32;
        let mut u1_1 = 0.0f32;
        let mut u1_2 = 0.0f32;
        let mut u1_3 = 0.0f32;

        let mut b_idx = lane;
        while b_idx < bpr {
            let g_sp = gate_sc[sc_base + rq * bpr + b_idx];
            let u_sp = up_sc[sc_base + rq * bpr + b_idx];
            let gs0 = unpack_ue5m3(g_sp >> sc_sh0);
            let gs1 = unpack_ue5m3(g_sp >> sc_sh1);
            let us0 = unpack_ue5m3(u_sp >> sc_sh0);
            let us1 = unpack_ue5m3(u_sp >> sc_sh1);

            let ghv0 = gate_hi[bp_base + r0_off + b_idx];
            let glv0 = gate_lo[bp_base + r0_off + b_idx];
            let ghv1 = gate_hi[bp_base + r1_off + b_idx];
            let glv1 = gate_lo[bp_base + r1_off + b_idx];
            let uhv0 = up_hi[bp_base + r0_off + b_idx];
            let ulv0 = up_lo[bp_base + r0_off + b_idx];
            let uhv1 = up_hi[bp_base + r1_off + b_idx];
            let ulv1 = up_lo[bp_base + r1_off + b_idx];

            let mut dg0_0 = 0.0f32;
            let mut dg0_1 = 0.0f32;
            let mut dg0_2 = 0.0f32;
            let mut dg0_3 = 0.0f32;
            let mut dg1_0 = 0.0f32;
            let mut dg1_1 = 0.0f32;
            let mut dg1_2 = 0.0f32;
            let mut dg1_3 = 0.0f32;

            let mut du0_0 = 0.0f32;
            let mut du0_1 = 0.0f32;
            let mut du0_2 = 0.0f32;
            let mut du0_3 = 0.0f32;
            let mut du1_0 = 0.0f32;
            let mut du1_1 = 0.0f32;
            let mut du1_2 = 0.0f32;
            let mut du1_3 = 0.0f32;

            let mut sx0 = 0.0f32;
            let mut sx1 = 0.0f32;
            let mut sx2 = 0.0f32;
            let mut sx3 = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let gh0 = ghv0.extract(half);
                let gl0 = glv0.extract(half);
                let gh1 = ghv1.extract(half);
                let gl1 = glv1.extract(half);
                let uh0 = uhv0.extract(half);
                let ul0 = ulv0.extract(half);
                let uh1 = uhv1.extract(half);
                let ul1 = ulv1.extract(half);
                let xb = b_idx * 8usize + half * 4usize;

                #[unroll]
                for k4 in 0..4usize {
                    let sh8 = (k4 * 8usize) as u32;
                    let ghh0 = gh0 >> sh8;
                    let gll0 = gl0 >> sh8;
                    let ghh1 = gh1 >> sh8;
                    let gll1 = gl1 >> sh8;
                    let uhh0 = uh0 >> sh8;
                    let ull0 = ul0 >> sh8;
                    let uhh1 = uh1 >> sh8;
                    let ull1 = ul1 >> sh8;

                    let xv0 = x_rot[xb0_base + xb + k4];
                    let x00 = xv0.extract(0usize);
                    let x01 = xv0.extract(1usize);
                    let x02 = xv0.extract(2usize);
                    let x03 = xv0.extract(3usize);
                    sx0 += x00 + x01 + x02 + x03;
                    dg0_0 = uprog24_dot4(ghh0, gll0, x00, x01, x02, x03, dg0_0);
                    dg1_0 = uprog24_dot4(ghh1, gll1, x00, x01, x02, x03, dg1_0);
                    du0_0 = uprog24_dot4(uhh0, ull0, x00, x01, x02, x03, du0_0);
                    du1_0 = uprog24_dot4(uhh1, ull1, x00, x01, x02, x03, du1_0);

                    if has1 {
                        let xv1 = x_rot[xb1_base + xb + k4];
                        let x10 = xv1.extract(0usize);
                        let x11 = xv1.extract(1usize);
                        let x12 = xv1.extract(2usize);
                        let x13 = xv1.extract(3usize);
                        sx1 += x10 + x11 + x12 + x13;
                        dg0_1 = uprog24_dot4(ghh0, gll0, x10, x11, x12, x13, dg0_1);
                        dg1_1 = uprog24_dot4(ghh1, gll1, x10, x11, x12, x13, dg1_1);
                        du0_1 = uprog24_dot4(uhh0, ull0, x10, x11, x12, x13, du0_1);
                        du1_1 = uprog24_dot4(uhh1, ull1, x10, x11, x12, x13, du1_1);
                    }
                    if has2 {
                        let xv2 = x_rot[xb2_base + xb + k4];
                        let x20 = xv2.extract(0usize);
                        let x21 = xv2.extract(1usize);
                        let x22 = xv2.extract(2usize);
                        let x23 = xv2.extract(3usize);
                        sx2 += x20 + x21 + x22 + x23;
                        dg0_2 = uprog24_dot4(ghh0, gll0, x20, x21, x22, x23, dg0_2);
                        dg1_2 = uprog24_dot4(ghh1, gll1, x20, x21, x22, x23, dg1_2);
                        du0_2 = uprog24_dot4(uhh0, ull0, x20, x21, x22, x23, du0_2);
                        du1_2 = uprog24_dot4(uhh1, ull1, x20, x21, x22, x23, du1_2);
                    }
                    if has3 {
                        let xv3 = x_rot[xb3_base + xb + k4];
                        let x30 = xv3.extract(0usize);
                        let x31 = xv3.extract(1usize);
                        let x32 = xv3.extract(2usize);
                        let x33 = xv3.extract(3usize);
                        sx3 += x30 + x31 + x32 + x33;
                        dg0_3 = uprog24_dot4(ghh0, gll0, x30, x31, x32, x33, dg0_3);
                        dg1_3 = uprog24_dot4(ghh1, gll1, x30, x31, x32, x33, dg1_3);
                        du0_3 = uprog24_dot4(uhh0, ull0, x30, x31, x32, x33, du0_3);
                        du1_3 = uprog24_dot4(uhh1, ull1, x30, x31, x32, x33, du1_3);
                    }
                }
            }

            let bx0 = 7.5f32 * sx0;
            g0_0 = fma(gs0, dg0_0 - bx0, g0_0);
            g1_0 = fma(gs1, dg1_0 - bx0, g1_0);
            u0_0 = fma(us0, du0_0 - bx0, u0_0);
            u1_0 = fma(us1, du1_0 - bx0, u1_0);
            if has1 {
                let bx1 = 7.5f32 * sx1;
                g0_1 = fma(gs0, dg0_1 - bx1, g0_1);
                g1_1 = fma(gs1, dg1_1 - bx1, g1_1);
                u0_1 = fma(us0, du0_1 - bx1, u0_1);
                u1_1 = fma(us1, du1_1 - bx1, u1_1);
            }
            if has2 {
                let bx2 = 7.5f32 * sx2;
                g0_2 = fma(gs0, dg0_2 - bx2, g0_2);
                g1_2 = fma(gs1, dg1_2 - bx2, g1_2);
                u0_2 = fma(us0, du0_2 - bx2, u0_2);
                u1_2 = fma(us1, du1_2 - bx2, u1_2);
            }
            if has3 {
                let bx3 = 7.5f32 * sx3;
                g0_3 = fma(gs0, dg0_3 - bx3, g0_3);
                g1_3 = fma(gs1, dg1_3 - bx3, g1_3);
                u0_3 = fma(us0, du0_3 - bx3, u0_3);
                u1_3 = fma(us1, du1_3 - bx3, u1_3);
            }

            b_idx += 16usize;
        }

        let sg0_0 = shuffle_sum_16(g0_0);
        let su0_0 = shuffle_sum_16(u0_0);
        let sg1_0 = shuffle_sum_16(g1_0);
        let su1_0 = shuffle_sum_16(u1_0);
        if lane == 0usize {
            let b = (tok0 * ku + sl0) * dff_u + row0;
            act_out[b] = moe_act_val(sg0_0, su0_0, alpha, limit, act_kind);
            if has_r1 {
                act_out[b + 1usize] = moe_act_val(sg1_0, su1_0, alpha, limit, act_kind);
            }
        }
        if has1 {
            let sg0_1 = shuffle_sum_16(g0_1);
            let su0_1 = shuffle_sum_16(u0_1);
            let sg1_1 = shuffle_sum_16(g1_1);
            let su1_1 = shuffle_sum_16(u1_1);
            if lane == 0usize {
                let b = (tok1 * ku + sl1) * dff_u + row0;
                act_out[b] = moe_act_val(sg0_1, su0_1, alpha, limit, act_kind);
                if has_r1 {
                    act_out[b + 1usize] = moe_act_val(sg1_1, su1_1, alpha, limit, act_kind);
                }
            }
        }
        if has2 {
            let sg0_2 = shuffle_sum_16(g0_2);
            let su0_2 = shuffle_sum_16(u0_2);
            let sg1_2 = shuffle_sum_16(g1_2);
            let su1_2 = shuffle_sum_16(u1_2);
            if lane == 0usize {
                let b = (tok2 * ku + sl2) * dff_u + row0;
                act_out[b] = moe_act_val(sg0_2, su0_2, alpha, limit, act_kind);
                if has_r1 {
                    act_out[b + 1usize] = moe_act_val(sg1_2, su1_2, alpha, limit, act_kind);
                }
            }
        }
        if has3 {
            let sg0_3 = shuffle_sum_16(g0_3);
            let su0_3 = shuffle_sum_16(u0_3);
            let sg1_3 = shuffle_sum_16(g1_3);
            let su1_3 = shuffle_sum_16(u1_3);
            if lane == 0usize {
                let b = (tok3 * ku + sl3) * dff_u + row0;
                act_out[b] = moe_act_val(sg0_3, su0_3, alpha, limit, act_kind);
                if has_r1 {
                    act_out[b + 1usize] = moe_act_val(sg1_3, su1_3, alpha, limit, act_kind);
                }
            }
        }
        t_off += 4usize;
    }
}

/// Token-grouped (`M <= 16` per expert tile) non-WMMA Stage 2 for `U_PROG24` MoE (`CubeDim = 128`, 8 Wave16s x 2 rows).
/// Reuses `down_hi/lo/sc` `vec2` loads across up to 4 active tokens per inner pass, writing unweighted `slot_out`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_down_uprog24_tiled_vec2_kernel(
    down_hi: &[Vector<u32, Const<2>>],
    down_lo: &[Vector<u32, Const<2>>],
    down_sc: &[u32],
    act_rot: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    tile_count: &[u32],
    slot_out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride_v2: u32,
    sc_exp_stride: u32,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let lane = tid % 16usize;
    let wave = tid / 16usize;
    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 32usize;
    let vec4_dff = dff_u / 4usize;

    let row0 = (CUBE_POS_X as usize) * 16usize + wave * 2usize;
    if row0 >= h_u {
        terminate!();
    }
    let row1 = row0 + 1usize;
    let has_r1 = row1 < h_u;
    let rq = row0 / 4usize;
    let sc_sh0 = ((row0 % 4usize) * 8usize) as u32;
    let sc_sh1 = sc_sh0 + 8u32;

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride_v2 as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let r0_off = row0 * bpr;
    let r1_off = if has_r1 { row1 * bpr } else { r0_off };

    let mut t_off = 0usize;
    while t_off < cnt {
        let tok0 = tile_meta[tm + 2usize + t_off * 2usize] as usize;
        let sl0 = tile_meta[tm + 3usize + t_off * 2usize] as usize;
        let has1 = t_off + 1usize < cnt;
        let has2 = t_off + 2usize < cnt;
        let has3 = t_off + 3usize < cnt;
        let slot0_idx = tok0 * ku + sl0;
        let slot1_idx = if has1 {
            (tile_meta[tm + 2usize + (t_off + 1usize) * 2usize] as usize) * ku
                + (tile_meta[tm + 3usize + (t_off + 1usize) * 2usize] as usize)
        } else {
            slot0_idx
        };
        let slot2_idx = if has2 {
            (tile_meta[tm + 2usize + (t_off + 2usize) * 2usize] as usize) * ku
                + (tile_meta[tm + 3usize + (t_off + 2usize) * 2usize] as usize)
        } else {
            slot0_idx
        };
        let slot3_idx = if has3 {
            (tile_meta[tm + 2usize + (t_off + 3usize) * 2usize] as usize) * ku
                + (tile_meta[tm + 3usize + (t_off + 3usize) * 2usize] as usize)
        } else {
            slot0_idx
        };

        let ab0_base = slot0_idx * vec4_dff;
        let ab1_base = slot1_idx * vec4_dff;
        let ab2_base = slot2_idx * vec4_dff;
        let ab3_base = slot3_idx * vec4_dff;

        let mut a0_0 = 0.0f32;
        let mut a0_1 = 0.0f32;
        let mut a0_2 = 0.0f32;
        let mut a0_3 = 0.0f32;
        let mut a1_0 = 0.0f32;
        let mut a1_1 = 0.0f32;
        let mut a1_2 = 0.0f32;
        let mut a1_3 = 0.0f32;

        let mut b_idx = lane;
        while b_idx < bpr {
            let sp = down_sc[sc_base + rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp >> sc_sh0);
            let s1 = unpack_ue5m3(sp >> sc_sh1);

            let hv0 = down_hi[bp_base + r0_off + b_idx];
            let lv0 = down_lo[bp_base + r0_off + b_idx];
            let hv1 = down_hi[bp_base + r1_off + b_idx];
            let lv1 = down_lo[bp_base + r1_off + b_idx];

            let mut d0_0 = 0.0f32;
            let mut d0_1 = 0.0f32;
            let mut d0_2 = 0.0f32;
            let mut d0_3 = 0.0f32;
            let mut d1_0 = 0.0f32;
            let mut d1_1 = 0.0f32;
            let mut d1_2 = 0.0f32;
            let mut d1_3 = 0.0f32;

            let mut sx0 = 0.0f32;
            let mut sx1 = 0.0f32;
            let mut sx2 = 0.0f32;
            let mut sx3 = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let l0 = lv0.extract(half);
                let h1 = hv1.extract(half);
                let l1 = lv1.extract(half);
                let ab = b_idx * 8usize + half * 4usize;

                #[unroll]
                for k4 in 0..4usize {
                    let sh8 = (k4 * 8usize) as u32;
                    let hh0 = h0 >> sh8;
                    let ll0 = l0 >> sh8;
                    let hh1 = h1 >> sh8;
                    let ll1 = l1 >> sh8;

                    let av0 = act_rot[ab0_base + ab + k4];
                    let a00 = av0.extract(0usize);
                    let a01 = av0.extract(1usize);
                    let a02 = av0.extract(2usize);
                    let a03 = av0.extract(3usize);
                    sx0 += a00 + a01 + a02 + a03;
                    d0_0 = uprog24_dot4(hh0, ll0, a00, a01, a02, a03, d0_0);
                    d1_0 = uprog24_dot4(hh1, ll1, a00, a01, a02, a03, d1_0);

                    if has1 {
                        let av1 = act_rot[ab1_base + ab + k4];
                        let a10 = av1.extract(0usize);
                        let a11 = av1.extract(1usize);
                        let a12 = av1.extract(2usize);
                        let a13 = av1.extract(3usize);
                        sx1 += a10 + a11 + a12 + a13;
                        d0_1 = uprog24_dot4(hh0, ll0, a10, a11, a12, a13, d0_1);
                        d1_1 = uprog24_dot4(hh1, ll1, a10, a11, a12, a13, d1_1);
                    }
                    if has2 {
                        let av2 = act_rot[ab2_base + ab + k4];
                        let a20 = av2.extract(0usize);
                        let a21 = av2.extract(1usize);
                        let a22 = av2.extract(2usize);
                        let a23 = av2.extract(3usize);
                        sx2 += a20 + a21 + a22 + a23;
                        d0_2 = uprog24_dot4(hh0, ll0, a20, a21, a22, a23, d0_2);
                        d1_2 = uprog24_dot4(hh1, ll1, a20, a21, a22, a23, d1_2);
                    }
                    if has3 {
                        let av3 = act_rot[ab3_base + ab + k4];
                        let a30 = av3.extract(0usize);
                        let a31 = av3.extract(1usize);
                        let a32 = av3.extract(2usize);
                        let a33 = av3.extract(3usize);
                        sx3 += a30 + a31 + a32 + a33;
                        d0_3 = uprog24_dot4(hh0, ll0, a30, a31, a32, a33, d0_3);
                        d1_3 = uprog24_dot4(hh1, ll1, a30, a31, a32, a33, d1_3);
                    }
                }
            }

            a0_0 = fma(s0, d0_0 - 7.5f32 * sx0, a0_0);
            a1_0 = fma(s1, d1_0 - 7.5f32 * sx0, a1_0);
            if has1 {
                let bx1 = 7.5f32 * sx1;
                a0_1 = fma(s0, d0_1 - bx1, a0_1);
                a1_1 = fma(s1, d1_1 - bx1, a1_1);
            }
            if has2 {
                let bx2 = 7.5f32 * sx2;
                a0_2 = fma(s0, d0_2 - bx2, a0_2);
                a1_2 = fma(s1, d1_2 - bx2, a1_2);
            }
            if has3 {
                let bx3 = 7.5f32 * sx3;
                a0_3 = fma(s0, d0_3 - bx3, a0_3);
                a1_3 = fma(s1, d1_3 - bx3, a1_3);
            }

            b_idx += 16usize;
        }

        let r0_0 = shuffle_sum_16(a0_0);
        let r1_0 = shuffle_sum_16(a1_0);
        if lane == 0usize {
            slot_out[slot0_idx * h_u + row0] = r0_0;
            if has_r1 {
                slot_out[slot0_idx * h_u + row1] = r1_0;
            }
        }
        if has1 {
            let r0_1 = shuffle_sum_16(a0_1);
            let r1_1 = shuffle_sum_16(a1_1);
            if lane == 0usize {
                slot_out[slot1_idx * h_u + row0] = r0_1;
                if has_r1 {
                    slot_out[slot1_idx * h_u + row1] = r1_1;
                }
            }
        }
        if has2 {
            let r0_2 = shuffle_sum_16(a0_2);
            let r1_2 = shuffle_sum_16(a1_2);
            if lane == 0usize {
                slot_out[slot2_idx * h_u + row0] = r0_2;
                if has_r1 {
                    slot_out[slot2_idx * h_u + row1] = r1_2;
                }
            }
        }
        if has3 {
            let r0_3 = shuffle_sum_16(a0_3);
            let r1_3 = shuffle_sum_16(a1_3);
            if lane == 0usize {
                slot_out[slot3_idx * h_u + row0] = r0_3;
                if has_r1 {
                    slot_out[slot3_idx * h_u + row1] = r1_3;
                }
            }
        }
        t_off += 4usize;
    }
}

/// Subgroup-invariant Wave16 (`CubeDim::new_1d(128)`, 8 Wave16s = 32 rows/WG) Stage 1 for `U_PROG24` MoE
/// with coalesced `vec2` loads, branchless `u4_to_f32_magic` FMA, and 1-barrier fused block-32 FWHT.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_gate_up_swiglu_uprog24_w16_vec2_kernel(
    gate_hi: &[Vector<u32, Const<2>>],
    gate_lo: &[Vector<u32, Const<2>>],
    gate_sc: &[u32],
    up_hi: &[Vector<u32, Const<2>>],
    up_lo: &[Vector<u32, Const<2>>],
    up_sc: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    top_idx: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride_v2: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
    #[comptime] draft_hi_only: bool,
    #[comptime] fuse_fwht: bool,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 16usize;
    let wave = tid / 16usize;
    let rq = (CUBE_POS_X as usize) * 8usize + wave;
    let slot = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;

    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 32usize;
    let row0 = rq * 4usize;

    let mut sh_fwht = Shared::<[f32]>::new_slice(32usize);

    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut g2 = 0.0f32;
    let mut g3 = 0.0f32;
    let mut u0 = 0.0f32;
    let mut u1 = 0.0f32;
    let mut u2 = 0.0f32;
    let mut u3 = 0.0f32;

    if row0 < dff_u {
        let exp_id = top_idx[t * ku + slot] as usize;
        let bp_base = exp_id * (bp_exp_stride_v2 as usize);
        let sc_base = exp_id * (sc_exp_stride as usize);
        let x_vec_base = t * (h_u / 4usize);

        let r0_off = row0 * bpr;
        let r1_off = if row0 + 1usize < dff_u {
            (row0 + 1usize) * bpr
        } else {
            r0_off
        };
        let r2_off = if row0 + 2usize < dff_u {
            (row0 + 2usize) * bpr
        } else {
            r0_off
        };
        let r3_off = if row0 + 3usize < dff_u {
            (row0 + 3usize) * bpr
        } else {
            r0_off
        };

        let mut b_idx = lane;
        while b_idx < bpr {
            let g_sp = gate_sc[sc_base + rq * bpr + b_idx];
            let u_sp = up_sc[sc_base + rq * bpr + b_idx];
            let gs0 = unpack_ue5m3(g_sp);
            let gs1 = unpack_ue5m3(g_sp >> 8u32);
            let gs2 = unpack_ue5m3(g_sp >> 16u32);
            let gs3 = unpack_ue5m3(g_sp >> 24u32);
            let us0 = unpack_ue5m3(u_sp);
            let us1 = unpack_ue5m3(u_sp >> 8u32);
            let us2 = unpack_ue5m3(u_sp >> 16u32);
            let us3 = unpack_ue5m3(u_sp >> 24u32);

            let mut dg0 = 0.0f32;
            let mut dg1 = 0.0f32;
            let mut dg2 = 0.0f32;
            let mut dg3 = 0.0f32;
            let mut du0 = 0.0f32;
            let mut du1 = 0.0f32;
            let mut du2 = 0.0f32;
            let mut du3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let xb = x_vec_base + b_idx * 8usize + half * 4usize;
                let xv0 = x_rot[xb];
                let xv1 = x_rot[xb + 1usize];
                let xv2 = x_rot[xb + 2usize];
                let xv3 = x_rot[xb + 3usize];
                sum_x += xv0.extract(0usize)
                    + xv0.extract(1usize)
                    + xv0.extract(2usize)
                    + xv0.extract(3usize)
                    + xv1.extract(0usize)
                    + xv1.extract(1usize)
                    + xv1.extract(2usize)
                    + xv1.extract(3usize)
                    + xv2.extract(0usize)
                    + xv2.extract(1usize)
                    + xv2.extract(2usize)
                    + xv2.extract(3usize)
                    + xv3.extract(0usize)
                    + xv3.extract(1usize)
                    + xv3.extract(2usize)
                    + xv3.extract(3usize);

                let gh0 = gate_hi[bp_base + r0_off + b_idx].extract(half);
                let gl0 = gate_lo[bp_base + r0_off + b_idx].extract(half);
                let gh1 = gate_hi[bp_base + r1_off + b_idx].extract(half);
                let gl1 = gate_lo[bp_base + r1_off + b_idx].extract(half);
                #[unroll]
                for k4 in 0..4usize {
                    let xv = if k4 == 0usize {
                        xv0
                    } else if k4 == 1usize {
                        xv1
                    } else if k4 == 2usize {
                        xv2
                    } else {
                        xv3
                    };
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    let sh8 = (k4 * 8usize) as u32;
                    if comptime!(draft_hi_only) {
                        dg0 = uprog24_draft_dot4(gh0 >> sh8, xf0, xf1, xf2, xf3, dg0);
                        dg1 = uprog24_draft_dot4(gh1 >> sh8, xf0, xf1, xf2, xf3, dg1);
                    } else {
                        dg0 = uprog24_dot4(gh0 >> sh8, gl0 >> sh8, xf0, xf1, xf2, xf3, dg0);
                        dg1 = uprog24_dot4(gh1 >> sh8, gl1 >> sh8, xf0, xf1, xf2, xf3, dg1);
                    }
                }

                let gh2 = gate_hi[bp_base + r2_off + b_idx].extract(half);
                let gl2 = gate_lo[bp_base + r2_off + b_idx].extract(half);
                let gh3 = gate_hi[bp_base + r3_off + b_idx].extract(half);
                let gl3 = gate_lo[bp_base + r3_off + b_idx].extract(half);
                #[unroll]
                for k4 in 0..4usize {
                    let xv = if k4 == 0usize {
                        xv0
                    } else if k4 == 1usize {
                        xv1
                    } else if k4 == 2usize {
                        xv2
                    } else {
                        xv3
                    };
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    let sh8 = (k4 * 8usize) as u32;
                    if comptime!(draft_hi_only) {
                        dg2 = uprog24_draft_dot4(gh2 >> sh8, xf0, xf1, xf2, xf3, dg2);
                        dg3 = uprog24_draft_dot4(gh3 >> sh8, xf0, xf1, xf2, xf3, dg3);
                    } else {
                        dg2 = uprog24_dot4(gh2 >> sh8, gl2 >> sh8, xf0, xf1, xf2, xf3, dg2);
                        dg3 = uprog24_dot4(gh3 >> sh8, gl3 >> sh8, xf0, xf1, xf2, xf3, dg3);
                    }
                }

                let uh0 = up_hi[bp_base + r0_off + b_idx].extract(half);
                let ul0 = up_lo[bp_base + r0_off + b_idx].extract(half);
                let uh1 = up_hi[bp_base + r1_off + b_idx].extract(half);
                let ul1 = up_lo[bp_base + r1_off + b_idx].extract(half);
                #[unroll]
                for k4 in 0..4usize {
                    let xv = if k4 == 0usize {
                        xv0
                    } else if k4 == 1usize {
                        xv1
                    } else if k4 == 2usize {
                        xv2
                    } else {
                        xv3
                    };
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    let sh8 = (k4 * 8usize) as u32;
                    if comptime!(draft_hi_only) {
                        du0 = uprog24_draft_dot4(uh0 >> sh8, xf0, xf1, xf2, xf3, du0);
                        du1 = uprog24_draft_dot4(uh1 >> sh8, xf0, xf1, xf2, xf3, du1);
                    } else {
                        du0 = uprog24_dot4(uh0 >> sh8, ul0 >> sh8, xf0, xf1, xf2, xf3, du0);
                        du1 = uprog24_dot4(uh1 >> sh8, ul1 >> sh8, xf0, xf1, xf2, xf3, du1);
                    }
                }

                let uh2 = up_hi[bp_base + r2_off + b_idx].extract(half);
                let ul2 = up_lo[bp_base + r2_off + b_idx].extract(half);
                let uh3 = up_hi[bp_base + r3_off + b_idx].extract(half);
                let ul3 = up_lo[bp_base + r3_off + b_idx].extract(half);
                #[unroll]
                for k4 in 0..4usize {
                    let xv = if k4 == 0usize {
                        xv0
                    } else if k4 == 1usize {
                        xv1
                    } else if k4 == 2usize {
                        xv2
                    } else {
                        xv3
                    };
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    let sh8 = (k4 * 8usize) as u32;
                    if comptime!(draft_hi_only) {
                        du2 = uprog24_draft_dot4(uh2 >> sh8, xf0, xf1, xf2, xf3, du2);
                        du3 = uprog24_draft_dot4(uh3 >> sh8, xf0, xf1, xf2, xf3, du3);
                    } else {
                        du2 = uprog24_dot4(uh2 >> sh8, ul2 >> sh8, xf0, xf1, xf2, xf3, du2);
                        du3 = uprog24_dot4(uh3 >> sh8, ul3 >> sh8, xf0, xf1, xf2, xf3, du3);
                    }
                }
            }
            if comptime!(draft_hi_only) {
                let x_bias = 6.0f32 * sum_x;
                g0 = fma(gs0, 4.0f32 * dg0 - x_bias, g0);
                g1 = fma(gs1, 4.0f32 * dg1 - x_bias, g1);
                g2 = fma(gs2, 4.0f32 * dg2 - x_bias, g2);
                g3 = fma(gs3, 4.0f32 * dg3 - x_bias, g3);
                u0 = fma(us0, 4.0f32 * du0 - x_bias, u0);
                u1 = fma(us1, 4.0f32 * du1 - x_bias, u1);
                u2 = fma(us2, 4.0f32 * du2 - x_bias, u2);
                u3 = fma(us3, 4.0f32 * du3 - x_bias, u3);
            } else {
                let x_bias = 7.5f32 * sum_x;
                g0 = fma(gs0, dg0 - x_bias, g0);
                g1 = fma(gs1, dg1 - x_bias, g1);
                g2 = fma(gs2, dg2 - x_bias, g2);
                g3 = fma(gs3, dg3 - x_bias, g3);
                u0 = fma(us0, du0 - x_bias, u0);
                u1 = fma(us1, du1 - x_bias, u1);
                u2 = fma(us2, du2 - x_bias, u2);
                u3 = fma(us3, du3 - x_bias, u3);
            }
            b_idx += 16usize;
        }
    }

    let sg0 = shuffle_sum_16(g0);
    let sg1 = shuffle_sum_16(g1);
    let sg2 = shuffle_sum_16(g2);
    let sg3 = shuffle_sum_16(g3);
    let su0 = shuffle_sum_16(u0);
    let su1 = shuffle_sum_16(u1);
    let su2 = shuffle_sum_16(u2);
    let su3 = shuffle_sum_16(u3);
    if comptime!(fuse_fwht) {
        if lane == 0usize {
            let f_base = wave * 4usize;
            sh_fwht[f_base] = if row0 < dff_u {
                moe_act_val(sg0, su0, alpha, limit, act_kind)
            } else {
                0.0f32
            };
            sh_fwht[f_base + 1usize] = if row0 + 1usize < dff_u {
                moe_act_val(sg1, su1, alpha, limit, act_kind)
            } else {
                0.0f32
            };
            sh_fwht[f_base + 2usize] = if row0 + 2usize < dff_u {
                moe_act_val(sg2, su2, alpha, limit, act_kind)
            } else {
                0.0f32
            };
            sh_fwht[f_base + 3usize] = if row0 + 3usize < dff_u {
                moe_act_val(sg3, su3, alpha, limit, act_kind)
            } else {
                0.0f32
            };
        }
        sync_cube();
        if tid < 32usize {
            let mut v = sh_fwht[tid];
            let p1 = plane_shuffle_xor(v, 1u32);
            v = select((tid & 1usize) != 0usize, p1 - v, v + p1);
            let p2 = plane_shuffle_xor(v, 2u32);
            v = select((tid & 2usize) != 0usize, p2 - v, v + p2);
            let p4 = plane_shuffle_xor(v, 4u32);
            v = select((tid & 4usize) != 0usize, p4 - v, v + p4);
            let p8 = plane_shuffle_xor(v, 8u32);
            v = select((tid & 8usize) != 0usize, p8 - v, v + p8);
            sh_fwht[tid] = v;
        }
        sync_cube();
        if tid < 32usize {
            let v_self = sh_fwht[tid];
            let v_peer = sh_fwht[tid ^ 16usize];
            let res = select((tid & 16usize) != 0usize, v_peer - v_self, v_self + v_peer)
                * 0.176_776_7_f32;
            let out_c = (CUBE_POS_X as usize) * 32usize + tid;
            if out_c < dff_u {
                act_out[(t * ku + slot) * dff_u + out_c] = res;
            }
        }
    } else if lane == 0usize && row0 < dff_u {
        let out_base = (t * ku + slot) * dff_u + row0;
        act_out[out_base] = moe_act_val(sg0, su0, alpha, limit, act_kind);
        if row0 + 1usize < dff_u {
            act_out[out_base + 1usize] = moe_act_val(sg1, su1, alpha, limit, act_kind);
        }
        if row0 + 2usize < dff_u {
            act_out[out_base + 2usize] = moe_act_val(sg2, su2, alpha, limit, act_kind);
        }
        if row0 + 3usize < dff_u {
            act_out[out_base + 3usize] = moe_act_val(sg3, su3, alpha, limit, act_kind);
        }
    }
}

/// Multi-plane vectorized Stage 1 for `U_PROG24` MoE with coalesced 64-bit `vec2` weight loads,
/// 128-bit `vec4` `x_rot` loads, and branchless `u4_to_f32_magic` + `fma`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_gate_up_swiglu_uprog24_vec4_kernel(
    gate_hi: &[Vector<u32, Const<2>>],
    gate_lo: &[Vector<u32, Const<2>>],
    gate_sc: &[u32],
    up_hi: &[Vector<u32, Const<2>>],
    up_lo: &[Vector<u32, Const<2>>],
    up_sc: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    top_idx: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride_v2: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
    #[comptime] draft_hi_only: bool,
    #[comptime] fuse_fwht: bool,
) {
    let n_planes = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let plane_in_cube = PLANE_POS as usize;
    let rq = (CUBE_POS_X as usize) * n_planes + plane_in_cube;
    let slot = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 32usize;
    let row0 = rq * 4usize;

    let mut sh_fwht = Shared::<[f32]>::new_slice(32usize);

    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut g2 = 0.0f32;
    let mut g3 = 0.0f32;
    let mut u0 = 0.0f32;
    let mut u1 = 0.0f32;
    let mut u2 = 0.0f32;
    let mut u3 = 0.0f32;

    if row0 < dff_u {
        let exp_id = top_idx[t * ku + slot] as usize;
        let bp_base = exp_id * (bp_exp_stride_v2 as usize);
        let sc_base = exp_id * (sc_exp_stride as usize);
        let x_vec_base = t * (h_u / 4usize);

        let r0_off = row0 * bpr;
        let r1_off = if row0 + 1usize < dff_u {
            (row0 + 1usize) * bpr
        } else {
            r0_off
        };
        let r2_off = if row0 + 2usize < dff_u {
            (row0 + 2usize) * bpr
        } else {
            r0_off
        };
        let r3_off = if row0 + 3usize < dff_u {
            (row0 + 3usize) * bpr
        } else {
            r0_off
        };

        let mut b_idx = lane;
        while b_idx < bpr {
            let g_sp = gate_sc[sc_base + rq * bpr + b_idx];
            let u_sp = up_sc[sc_base + rq * bpr + b_idx];
            let gs0 = unpack_ue5m3(g_sp);
            let gs1 = unpack_ue5m3(g_sp >> 8u32);
            let gs2 = unpack_ue5m3(g_sp >> 16u32);
            let gs3 = unpack_ue5m3(g_sp >> 24u32);
            let us0 = unpack_ue5m3(u_sp);
            let us1 = unpack_ue5m3(u_sp >> 8u32);
            let us2 = unpack_ue5m3(u_sp >> 16u32);
            let us3 = unpack_ue5m3(u_sp >> 24u32);

            let ghv0 = gate_hi[bp_base + r0_off + b_idx];
            let ghv1 = gate_hi[bp_base + r1_off + b_idx];
            let ghv2 = gate_hi[bp_base + r2_off + b_idx];
            let ghv3 = gate_hi[bp_base + r3_off + b_idx];
            let uhv0 = up_hi[bp_base + r0_off + b_idx];
            let uhv1 = up_hi[bp_base + r1_off + b_idx];
            let uhv2 = up_hi[bp_base + r2_off + b_idx];
            let uhv3 = up_hi[bp_base + r3_off + b_idx];
            let glv0 = gate_lo[bp_base + r0_off + b_idx];
            let glv1 = gate_lo[bp_base + r1_off + b_idx];
            let glv2 = gate_lo[bp_base + r2_off + b_idx];
            let glv3 = gate_lo[bp_base + r3_off + b_idx];
            let ulv0 = up_lo[bp_base + r0_off + b_idx];
            let ulv1 = up_lo[bp_base + r1_off + b_idx];
            let ulv2 = up_lo[bp_base + r2_off + b_idx];
            let ulv3 = up_lo[bp_base + r3_off + b_idx];

            let mut dg0 = 0.0f32;
            let mut dg1 = 0.0f32;
            let mut dg2 = 0.0f32;
            let mut dg3 = 0.0f32;
            let mut du0 = 0.0f32;
            let mut du1 = 0.0f32;
            let mut du2 = 0.0f32;
            let mut du3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let gh0 = ghv0.extract(half);
                let gh1 = ghv1.extract(half);
                let gh2 = ghv2.extract(half);
                let gh3 = ghv3.extract(half);
                let uh0 = uhv0.extract(half);
                let uh1 = uhv1.extract(half);
                let uh2 = uhv2.extract(half);
                let uh3 = uhv3.extract(half);
                let gl0 = glv0.extract(half);
                let gl1 = glv1.extract(half);
                let gl2 = glv2.extract(half);
                let gl3 = glv3.extract(half);
                let ul0 = ulv0.extract(half);
                let ul1 = ulv1.extract(half);
                let ul2 = ulv2.extract(half);
                let ul3 = ulv3.extract(half);

                let xb = x_vec_base + b_idx * 8usize + half * 4usize;

                #[unroll]
                for k4 in 0..4usize {
                    let xv = x_rot[xb + k4];
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    sum_x += xf0 + xf1 + xf2 + xf3;
                    let sh8 = (k4 * 8usize) as u32;

                    if comptime!(draft_hi_only) {
                        dg0 = uprog24_draft_dot4(gh0 >> sh8, xf0, xf1, xf2, xf3, dg0);
                        dg1 = uprog24_draft_dot4(gh1 >> sh8, xf0, xf1, xf2, xf3, dg1);
                        dg2 = uprog24_draft_dot4(gh2 >> sh8, xf0, xf1, xf2, xf3, dg2);
                        dg3 = uprog24_draft_dot4(gh3 >> sh8, xf0, xf1, xf2, xf3, dg3);
                        du0 = uprog24_draft_dot4(uh0 >> sh8, xf0, xf1, xf2, xf3, du0);
                        du1 = uprog24_draft_dot4(uh1 >> sh8, xf0, xf1, xf2, xf3, du1);
                        du2 = uprog24_draft_dot4(uh2 >> sh8, xf0, xf1, xf2, xf3, du2);
                        du3 = uprog24_draft_dot4(uh3 >> sh8, xf0, xf1, xf2, xf3, du3);
                    } else {
                        dg0 = uprog24_dot4(gh0 >> sh8, gl0 >> sh8, xf0, xf1, xf2, xf3, dg0);
                        dg1 = uprog24_dot4(gh1 >> sh8, gl1 >> sh8, xf0, xf1, xf2, xf3, dg1);
                        dg2 = uprog24_dot4(gh2 >> sh8, gl2 >> sh8, xf0, xf1, xf2, xf3, dg2);
                        dg3 = uprog24_dot4(gh3 >> sh8, gl3 >> sh8, xf0, xf1, xf2, xf3, dg3);
                        du0 = uprog24_dot4(uh0 >> sh8, ul0 >> sh8, xf0, xf1, xf2, xf3, du0);
                        du1 = uprog24_dot4(uh1 >> sh8, ul1 >> sh8, xf0, xf1, xf2, xf3, du1);
                        du2 = uprog24_dot4(uh2 >> sh8, ul2 >> sh8, xf0, xf1, xf2, xf3, du2);
                        du3 = uprog24_dot4(uh3 >> sh8, ul3 >> sh8, xf0, xf1, xf2, xf3, du3);
                    }
                }
            }
            if comptime!(draft_hi_only) {
                let x_bias = 6.0f32 * sum_x;
                g0 = fma(gs0, 4.0f32 * dg0 - x_bias, g0);
                g1 = fma(gs1, 4.0f32 * dg1 - x_bias, g1);
                g2 = fma(gs2, 4.0f32 * dg2 - x_bias, g2);
                g3 = fma(gs3, 4.0f32 * dg3 - x_bias, g3);
                u0 = fma(us0, 4.0f32 * du0 - x_bias, u0);
                u1 = fma(us1, 4.0f32 * du1 - x_bias, u1);
                u2 = fma(us2, 4.0f32 * du2 - x_bias, u2);
                u3 = fma(us3, 4.0f32 * du3 - x_bias, u3);
            } else {
                let x_bias = 7.5f32 * sum_x;
                g0 = fma(gs0, dg0 - x_bias, g0);
                g1 = fma(gs1, dg1 - x_bias, g1);
                g2 = fma(gs2, dg2 - x_bias, g2);
                g3 = fma(gs3, dg3 - x_bias, g3);
                u0 = fma(us0, du0 - x_bias, u0);
                u1 = fma(us1, du1 - x_bias, u1);
                u2 = fma(us2, du2 - x_bias, u2);
                u3 = fma(us3, du3 - x_bias, u3);
            }
            b_idx += stride;
        }
    }

    let sg0 = plane_sum(g0);
    let sg1 = plane_sum(g1);
    let sg2 = plane_sum(g2);
    let sg3 = plane_sum(g3);
    let su0 = plane_sum(u0);
    let su1 = plane_sum(u1);
    let su2 = plane_sum(u2);
    let su3 = plane_sum(u3);
    if comptime!(fuse_fwht) {
        if UNIT_POS_PLANE == 0u32 {
            let f_base = plane_in_cube * 4usize;
            sh_fwht[f_base] = if row0 < dff_u {
                moe_act_val(sg0, su0, alpha, limit, act_kind)
            } else {
                0.0f32
            };
            sh_fwht[f_base + 1usize] = if row0 + 1usize < dff_u {
                moe_act_val(sg1, su1, alpha, limit, act_kind)
            } else {
                0.0f32
            };
            sh_fwht[f_base + 2usize] = if row0 + 2usize < dff_u {
                moe_act_val(sg2, su2, alpha, limit, act_kind)
            } else {
                0.0f32
            };
            sh_fwht[f_base + 3usize] = if row0 + 3usize < dff_u {
                moe_act_val(sg3, su3, alpha, limit, act_kind)
            } else {
                0.0f32
            };
        }
        sync_cube();
        if UNIT_POS_X < 32u32 {
            let tid = UNIT_POS_X as usize;
            let out_c = (CUBE_POS_X as usize) * 32usize + tid;
            if out_c < dff_u {
                act_out[(t * ku + slot) * dff_u + out_c] =
                    moe_shuffle_fwht32_lane(sh_fwht[tid], UNIT_POS_X);
            }
        }
    } else if UNIT_POS_PLANE == 0u32 && row0 < dff_u {
        let out_base = (t * ku + slot) * dff_u + row0;
        act_out[out_base] = moe_act_val(sg0, su0, alpha, limit, act_kind);
        if row0 + 1usize < dff_u {
            act_out[out_base + 1usize] = moe_act_val(sg1, su1, alpha, limit, act_kind);
        }
        if row0 + 2usize < dff_u {
            act_out[out_base + 2usize] = moe_act_val(sg2, su2, alpha, limit, act_kind);
        }
        if row0 + 3usize < dff_u {
            act_out[out_base + 3usize] = moe_act_val(sg3, su3, alpha, limit, act_kind);
        }
    }
}

/// Multi-plane vectorized Stage 2 for `U_PROG24` MoE with coalesced 64-bit `vec2` weight loads
/// and 128-bit `vec4` `act_rot` loads.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_down_weighted_uprog24_vec4_kernel(
    down_hi: &[Vector<u32, Const<2>>],
    down_lo: &[Vector<u32, Const<2>>],
    down_sc: &[u32],
    act_rot: &[Vector<f32, Const<4>>],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride_v2: u32,
    sc_exp_stride: u32,
    #[comptime] has_shared: bool,
    #[comptime] draft_hi_only: bool,
) {
    let n_planes = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let rq = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let t = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let h_u = h as usize;
    let row0 = rq * 4usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 32usize;

    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;
    let mut total2 = 0.0f32;
    let mut total3 = 0.0f32;

    if row0 < h_u {
        let r0_off = row0 * bpr;
        let r1_off = if row0 + 1usize < h_u {
            (row0 + 1usize) * bpr
        } else {
            r0_off
        };
        let r2_off = if row0 + 2usize < h_u {
            (row0 + 2usize) * bpr
        } else {
            r0_off
        };
        let r3_off = if row0 + 3usize < h_u {
            (row0 + 3usize) * bpr
        } else {
            r0_off
        };

        let total_blocks = ku * bpr;
        let mut idx = lane;
        while idx < total_blocks {
            let slot = idx / bpr;
            let w_exp = top_w[t * ku + slot];
            if w_exp > 0.0f32 {
                let b_idx = idx - slot * bpr;
                let exp_id = top_idx[t * ku + slot] as usize;
                let bp_base = exp_id * (bp_exp_stride_v2 as usize);
                let sc_base = exp_id * (sc_exp_stride as usize);
                let a_vec_base = (t * ku + slot) * (dff_u / 4usize);

                let sp = down_sc[sc_base + rq * bpr + b_idx];
                let ws0 = w_exp * unpack_ue5m3(sp);
                let ws1 = w_exp * unpack_ue5m3(sp >> 8u32);
                let ws2 = w_exp * unpack_ue5m3(sp >> 16u32);
                let ws3 = w_exp * unpack_ue5m3(sp >> 24u32);

                let mut d0 = 0.0f32;
                let mut d1 = 0.0f32;
                let mut d2 = 0.0f32;
                let mut d3 = 0.0f32;
                let mut sum_x = 0.0f32;

                #[unroll]
                for half in 0..2usize {
                    let ab = a_vec_base + b_idx * 8usize + half * 4usize;
                    let av0 = act_rot[ab];
                    let av1 = act_rot[ab + 1usize];
                    let av2 = act_rot[ab + 2usize];
                    let av3 = act_rot[ab + 3usize];
                    sum_x += av0.extract(0usize)
                        + av0.extract(1usize)
                        + av0.extract(2usize)
                        + av0.extract(3usize)
                        + av1.extract(0usize)
                        + av1.extract(1usize)
                        + av1.extract(2usize)
                        + av1.extract(3usize)
                        + av2.extract(0usize)
                        + av2.extract(1usize)
                        + av2.extract(2usize)
                        + av2.extract(3usize)
                        + av3.extract(0usize)
                        + av3.extract(1usize)
                        + av3.extract(2usize)
                        + av3.extract(3usize);

                    let h0 = down_hi[bp_base + r0_off + b_idx].extract(half);
                    let l0 = down_lo[bp_base + r0_off + b_idx].extract(half);
                    let h1 = down_hi[bp_base + r1_off + b_idx].extract(half);
                    let l1 = down_lo[bp_base + r1_off + b_idx].extract(half);
                    #[unroll]
                    for k4 in 0..4usize {
                        let av = if k4 == 0usize {
                            av0
                        } else if k4 == 1usize {
                            av1
                        } else if k4 == 2usize {
                            av2
                        } else {
                            av3
                        };
                        let af0 = av.extract(0usize);
                        let af1 = av.extract(1usize);
                        let af2 = av.extract(2usize);
                        let af3 = av.extract(3usize);
                        let sh8 = (k4 * 8usize) as u32;
                        if comptime!(draft_hi_only) {
                            d0 = uprog24_draft_dot4(h0 >> sh8, af0, af1, af2, af3, d0);
                            d1 = uprog24_draft_dot4(h1 >> sh8, af0, af1, af2, af3, d1);
                        } else {
                            d0 = uprog24_dot4(h0 >> sh8, l0 >> sh8, af0, af1, af2, af3, d0);
                            d1 = uprog24_dot4(h1 >> sh8, l1 >> sh8, af0, af1, af2, af3, d1);
                        }
                    }

                    let h2 = down_hi[bp_base + r2_off + b_idx].extract(half);
                    let l2 = down_lo[bp_base + r2_off + b_idx].extract(half);
                    let h3 = down_hi[bp_base + r3_off + b_idx].extract(half);
                    let l3 = down_lo[bp_base + r3_off + b_idx].extract(half);
                    #[unroll]
                    for k4 in 0..4usize {
                        let av = if k4 == 0usize {
                            av0
                        } else if k4 == 1usize {
                            av1
                        } else if k4 == 2usize {
                            av2
                        } else {
                            av3
                        };
                        let af0 = av.extract(0usize);
                        let af1 = av.extract(1usize);
                        let af2 = av.extract(2usize);
                        let af3 = av.extract(3usize);
                        let sh8 = (k4 * 8usize) as u32;
                        if comptime!(draft_hi_only) {
                            d2 = uprog24_draft_dot4(h2 >> sh8, af0, af1, af2, af3, d2);
                            d3 = uprog24_draft_dot4(h3 >> sh8, af0, af1, af2, af3, d3);
                        } else {
                            d2 = uprog24_dot4(h2 >> sh8, l2 >> sh8, af0, af1, af2, af3, d2);
                            d3 = uprog24_dot4(h3 >> sh8, l3 >> sh8, af0, af1, af2, af3, d3);
                        }
                    }
                }
                if comptime!(draft_hi_only) {
                    let x_bias = 6.0f32 * sum_x;
                    total0 = fma(ws0, 4.0f32 * d0 - x_bias, total0);
                    total1 = fma(ws1, 4.0f32 * d1 - x_bias, total1);
                    total2 = fma(ws2, 4.0f32 * d2 - x_bias, total2);
                    total3 = fma(ws3, 4.0f32 * d3 - x_bias, total3);
                } else {
                    let x_bias = 7.5f32 * sum_x;
                    total0 = fma(ws0, d0 - x_bias, total0);
                    total1 = fma(ws1, d1 - x_bias, total1);
                    total2 = fma(ws2, d2 - x_bias, total2);
                    total3 = fma(ws3, d3 - x_bias, total3);
                }
            }
            idx += stride;
        }
    }

    let r0 = plane_sum(total0);
    let r1 = plane_sum(total1);
    let r2 = plane_sum(total2);
    let r3 = plane_sum(total3);
    if UNIT_POS_PLANE == 0u32 && row0 < h_u {
        let out_off = t * h_u + row0;
        out[out_off] = if has_shared {
            r0 + shared_out[out_off]
        } else {
            r0
        };
        if row0 + 1usize < h_u {
            out[out_off + 1usize] = if has_shared {
                r1 + shared_out[out_off + 1usize]
            } else {
                r1
            };
        }
        if row0 + 2usize < h_u {
            out[out_off + 2usize] = if has_shared {
                r2 + shared_out[out_off + 2usize]
            } else {
                r2
            };
        }
        if row0 + 3usize < h_u {
            out[out_off + 3usize] = if has_shared {
                r3 + shared_out[out_off + 3usize]
            } else {
                r3
            };
        }
    }
}

/// Wave16-invariant native `dp4a` Stage 1 (`gate` + `up` + `SwiGLU` + fused block-32 FWHT + `Q8_1`) for `U_PROG24` MoE.
/// `CubeCount = (d_ff/32, k_used, batch)`, `CubeDim = 128` (8 logical Wave16s × 4 rows = 32 rows/WG).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_gate_up_swiglu_uprog24_w16_dp4a_kernel(
    gate_hi: &[Vector<u32, Const<2>>],
    gate_lo: &[Vector<u32, Const<2>>],
    gate_sc: &[u32],
    up_hi: &[Vector<u32, Const<2>>],
    up_lo: &[Vector<u32, Const<2>>],
    up_sc: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    top_idx: &[u32],
    act_q8_qs: &mut [u32],
    act_q8_scales: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride_v2: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] use_oai: bool,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 16usize;
    let wave = tid / 16usize;
    let rq = (CUBE_POS_X as usize) * 8usize + wave;
    let slot = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;

    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 32usize;
    let row0 = rq * 4usize;

    let mut sh_fwht = Shared::<[f32]>::new_slice(32usize);
    let mut sh_amax = Shared::<[f32]>::new_slice(2usize);

    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut g2 = 0.0f32;
    let mut g3 = 0.0f32;
    let mut u0 = 0.0f32;
    let mut u1 = 0.0f32;
    let mut u2 = 0.0f32;
    let mut u3 = 0.0f32;

    if row0 < dff_u {
        let exp_id = top_idx[t * ku + slot] as usize;
        let bp_base = exp_id * (bp_exp_stride_v2 as usize);
        let sc_base = exp_id * (sc_exp_stride as usize);
        let x_blk_base = t * bpr;

        let r0_off = row0 * bpr;
        let r1_off = if row0 + 1usize < dff_u {
            (row0 + 1usize) * bpr
        } else {
            r0_off
        };
        let r2_off = if row0 + 2usize < dff_u {
            (row0 + 2usize) * bpr
        } else {
            r0_off
        };
        let r3_off = if row0 + 3usize < dff_u {
            (row0 + 3usize) * bpr
        } else {
            r0_off
        };
        let ones = 0x0101_0101i32;

        let mut b_idx = lane;
        while b_idx < bpr {
            let g_sp = gate_sc[sc_base + rq * bpr + b_idx];
            let u_sp = up_sc[sc_base + rq * bpr + b_idx];
            let gs0 = unpack_ue5m3(g_sp);
            let gs1 = unpack_ue5m3(g_sp >> 8u32);
            let gs2 = unpack_ue5m3(g_sp >> 16u32);
            let gs3 = unpack_ue5m3(g_sp >> 24u32);
            let us0 = unpack_ue5m3(u_sp);
            let us1 = unpack_ue5m3(u_sp >> 8u32);
            let us2 = unpack_ue5m3(u_sp >> 16u32);
            let us3 = unpack_ue5m3(u_sp >> 24u32);

            let xb = x_blk_base + b_idx;
            let xq0 = x_q8_qs[xb * 2usize];
            let xq1 = x_q8_qs[xb * 2usize + 1usize];
            let xd = x_q8_scales[xb];

            let mut sx_i = 0i32;
            #[unroll]
            for k4 in 0..4usize {
                sx_i = dp4a(ones, i32::reinterpret(xq0.extract(k4)), sx_i);
                sx_i = dp4a(ones, i32::reinterpret(xq1.extract(k4)), sx_i);
            }
            let x_bias = 7.5f32 * f32::cast_from(sx_i);

            // Gate rows 0, 1
            {
                let gh0 = gate_hi[bp_base + r0_off + b_idx];
                let gl0 = gate_lo[bp_base + r0_off + b_idx];
                let gh1 = gate_hi[bp_base + r1_off + b_idx];
                let gl1 = gate_lo[bp_base + r1_off + b_idx];
                let mut d0 = 0i32;
                let mut d1 = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let h0 = gh0.extract(half);
                    let l0 = gl0.extract(half);
                    let h1 = gh1.extract(half);
                    let l1 = gl1.extract(half);
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh8 = (k4 * 8usize) as u32;
                        d0 = dp4a(uprog24_u8x4(h0 >> sh8, l0 >> sh8), xw, d0);
                        d1 = dp4a(uprog24_u8x4(h1 >> sh8, l1 >> sh8), xw, d1);
                    }
                }
                g0 = fma(gs0 * xd, f32::cast_from(d0) - x_bias, g0);
                g1 = fma(gs1 * xd, f32::cast_from(d1) - x_bias, g1);
            }

            // Gate rows 2, 3
            {
                let gh2 = gate_hi[bp_base + r2_off + b_idx];
                let gl2 = gate_lo[bp_base + r2_off + b_idx];
                let gh3 = gate_hi[bp_base + r3_off + b_idx];
                let gl3 = gate_lo[bp_base + r3_off + b_idx];
                let mut d2 = 0i32;
                let mut d3 = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let h2 = gh2.extract(half);
                    let l2 = gl2.extract(half);
                    let h3 = gh3.extract(half);
                    let l3 = gl3.extract(half);
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh8 = (k4 * 8usize) as u32;
                        d2 = dp4a(uprog24_u8x4(h2 >> sh8, l2 >> sh8), xw, d2);
                        d3 = dp4a(uprog24_u8x4(h3 >> sh8, l3 >> sh8), xw, d3);
                    }
                }
                g2 = fma(gs2 * xd, f32::cast_from(d2) - x_bias, g2);
                g3 = fma(gs3 * xd, f32::cast_from(d3) - x_bias, g3);
            }

            // Up rows 0, 1
            {
                let uh0 = up_hi[bp_base + r0_off + b_idx];
                let ul0 = up_lo[bp_base + r0_off + b_idx];
                let uh1 = up_hi[bp_base + r1_off + b_idx];
                let ul1 = up_lo[bp_base + r1_off + b_idx];
                let mut d0 = 0i32;
                let mut d1 = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let h0 = uh0.extract(half);
                    let l0 = ul0.extract(half);
                    let h1 = uh1.extract(half);
                    let l1 = ul1.extract(half);
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh8 = (k4 * 8usize) as u32;
                        d0 = dp4a(uprog24_u8x4(h0 >> sh8, l0 >> sh8), xw, d0);
                        d1 = dp4a(uprog24_u8x4(h1 >> sh8, l1 >> sh8), xw, d1);
                    }
                }
                u0 = fma(us0 * xd, f32::cast_from(d0) - x_bias, u0);
                u1 = fma(us1 * xd, f32::cast_from(d1) - x_bias, u1);
            }

            // Up rows 2, 3
            {
                let uh2 = up_hi[bp_base + r2_off + b_idx];
                let ul2 = up_lo[bp_base + r2_off + b_idx];
                let uh3 = up_hi[bp_base + r3_off + b_idx];
                let ul3 = up_lo[bp_base + r3_off + b_idx];
                let mut d2 = 0i32;
                let mut d3 = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let h2 = uh2.extract(half);
                    let l2 = ul2.extract(half);
                    let h3 = uh3.extract(half);
                    let l3 = ul3.extract(half);
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh8 = (k4 * 8usize) as u32;
                        d2 = dp4a(uprog24_u8x4(h2 >> sh8, l2 >> sh8), xw, d2);
                        d3 = dp4a(uprog24_u8x4(h3 >> sh8, l3 >> sh8), xw, d3);
                    }
                }
                u2 = fma(us2 * xd, f32::cast_from(d2) - x_bias, u2);
                u3 = fma(us3 * xd, f32::cast_from(d3) - x_bias, u3);
            }

            b_idx += 16usize;
        }
    }

    let sg0 = shuffle_sum_16(g0);
    let sg1 = shuffle_sum_16(g1);
    let sg2 = shuffle_sum_16(g2);
    let sg3 = shuffle_sum_16(g3);
    let su0 = shuffle_sum_16(u0);
    let su1 = shuffle_sum_16(u1);
    let su2 = shuffle_sum_16(u2);
    let su3 = shuffle_sum_16(u3);
    if lane == 0usize {
        let f_base = wave * 4usize;
        sh_fwht[f_base] = if row0 < dff_u {
            swiglu_act_val(sg0, su0, alpha, limit, use_oai)
        } else {
            0.0f32
        };
        sh_fwht[f_base + 1usize] = if row0 + 1usize < dff_u {
            swiglu_act_val(sg1, su1, alpha, limit, use_oai)
        } else {
            0.0f32
        };
        sh_fwht[f_base + 2usize] = if row0 + 2usize < dff_u {
            swiglu_act_val(sg2, su2, alpha, limit, use_oai)
        } else {
            0.0f32
        };
        sh_fwht[f_base + 3usize] = if row0 + 3usize < dff_u {
            swiglu_act_val(sg3, su3, alpha, limit, use_oai)
        } else {
            0.0f32
        };
    }
    sync_cube();
    if tid < 32usize {
        let mut v = sh_fwht[tid];
        let p1 = plane_shuffle_xor(v, 1u32);
        v = select((tid & 1usize) != 0usize, p1 - v, v + p1);
        let p2 = plane_shuffle_xor(v, 2u32);
        v = select((tid & 2usize) != 0usize, p2 - v, v + p2);
        let p4 = plane_shuffle_xor(v, 4u32);
        v = select((tid & 4usize) != 0usize, p4 - v, v + p4);
        let p8 = plane_shuffle_xor(v, 8u32);
        v = select((tid & 8usize) != 0usize, p8 - v, v + p8);
        sh_fwht[tid] = v;
    }
    sync_cube();
    let res = if tid < 32usize {
        let v_self = sh_fwht[tid];
        let v_peer = sh_fwht[tid ^ 16usize];
        select((tid & 16usize) != 0usize, v_peer - v_self, v_self + v_peer) * 0.176_776_7_f32
    } else {
        0.0f32
    };
    let mut amax = f32::abs(res);
    amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
    if lane == 0usize && wave < 2usize {
        sh_amax[wave] = amax;
    }
    sync_cube();
    if tid < 32usize {
        let bmax = f32::max(sh_amax[0usize], sh_amax[1usize]);
        let d = bmax / 127.0f32;
        let inv_d = select(bmax > 0.0f32, 127.0f32 / bmax, 0.0f32);
        let q = i32::cast_from(f32::clamp(f32::round(res * inv_d), -127.0f32, 127.0f32));
        let b0 = u32::reinterpret(q) & 0xFFu32;
        let b1 = plane_shuffle_xor(b0, 1u32);
        let pair = b0 | (b1 << 8u32);
        let pair_hi = plane_shuffle_xor(pair, 2u32);
        let out_blk = (t * ku + slot) * (dff_u / 32usize) + (CUBE_POS_X as usize);
        if tid == 0usize {
            act_q8_scales[out_blk] = d;
        }
        if (tid % 4usize) == 0usize {
            act_q8_qs[out_blk * 8usize + tid / 4usize] = pair | (pair_hi << 16u32);
        }
    }
}

/// High-occupancy `dp4a` Stage 2 (`down` weighted across `k_used` slots) for `U_PROG24` MoE.
/// `CubeDim = 64` (4 logical Wave16s × 2 rows = 8 rows/WG), invariant to subgroup width `16..32`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_down_weighted_uprog24_w16_dp4a_kernel(
    down_hi: &[Vector<u32, Const<2>>],
    down_lo: &[Vector<u32, Const<2>>],
    down_sc: &[u32],
    act_q8_qs: &[Vector<u32, Const<4>>],
    act_q8_scales: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    shared_gate: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride_v2: u32,
    sc_exp_stride: u32,
    #[comptime] has_shared: bool,
    #[comptime] has_shared_gate: bool,
) {
    let tid = UNIT_POS_X as usize;
    let sub16 = tid / 16usize;
    let lane = tid % 16usize;
    let n_sub16 = (CUBE_DIM_X as usize) / 16usize;
    let row0 = ((CUBE_POS_X as usize) * n_sub16 + sub16) * 2usize;
    let row1 = row0 + 1usize;
    let t = CUBE_POS_Y as usize;

    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 32usize;

    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;

    if row0 < h_u {
        let r1 = if row1 < h_u { row1 } else { row0 };
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let rq = row0 / 4usize;
        let sh_lo = ((row0 % 4usize) * 8usize) as u32;
        let ones = 0x0101_0101i32;

        let total_blocks = ku * bpr;
        let mut idx = lane;
        while idx < total_blocks {
            let slot = idx / bpr;
            let w_exp = top_w[t * ku + slot];
            if w_exp > 0.0f32 {
                let b_idx = idx - slot * bpr;
                let exp_id = top_idx[t * ku + slot] as usize;
                let bp_base = exp_id * (bp_exp_stride_v2 as usize);
                let sc_base = exp_id * (sc_exp_stride as usize);
                let a_blk = (t * ku + slot) * bpr + b_idx;

                let sp = down_sc[sc_base + rq * bpr + b_idx];
                let ws0 = w_exp * unpack_ue5m3(sp >> sh_lo);
                let ws1 = w_exp * unpack_ue5m3(sp >> (sh_lo + 8u32));

                let xq0 = act_q8_qs[a_blk * 2usize];
                let xq1 = act_q8_qs[a_blk * 2usize + 1usize];
                let xd = act_q8_scales[a_blk];

                let hv0 = down_hi[bp_base + o0 + b_idx];
                let lv0 = down_lo[bp_base + o0 + b_idx];
                let hv1 = down_hi[bp_base + o1 + b_idx];
                let lv1 = down_lo[bp_base + o1 + b_idx];

                let mut d0 = 0i32;
                let mut d1 = 0i32;
                let mut sx_i = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let h0 = hv0.extract(half);
                    let l0 = lv0.extract(half);
                    let h1 = hv1.extract(half);
                    let l1 = lv1.extract(half);
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh8 = (k4 * 8usize) as u32;
                        sx_i = dp4a(ones, xw, sx_i);
                        d0 = dp4a(uprog24_u8x4(h0 >> sh8, l0 >> sh8), xw, d0);
                        d1 = dp4a(uprog24_u8x4(h1 >> sh8, l1 >> sh8), xw, d1);
                    }
                }
                let x_bias = 7.5f32 * f32::cast_from(sx_i);
                total0 = fma(ws0 * xd, f32::cast_from(d0) - x_bias, total0);
                total1 = fma(ws1 * xd, f32::cast_from(d1) - x_bias, total1);
            }
            idx += 16usize;
        }
    }

    let r0 = shuffle_sum_16(total0);
    let r1 = shuffle_sum_16(total1);
    if lane == 0usize && row0 < h_u {
        let out_off = t * h_u + row0;
        let sg = if has_shared && has_shared_gate {
            1.0f32 / (1.0f32 + f32::exp(-shared_gate[t]))
        } else {
            f32::new(1.0f32)
        };
        out[out_off] = if has_shared {
            r0 + shared_out[out_off] * sg
        } else {
            r0
        };
        if row1 < h_u {
            out[out_off + 1usize] = if has_shared {
                r1 + shared_out[out_off + 1usize] * sg
            } else {
                r1
            };
        }
    }
}

/// Expert-tiled `dp4a` Stage 1 (`gate` & `up` + `SwiGLU` + `FWHT_32` + `Q8_1`) for `U_PROG24` MoE prefill/verify (`batch >= 2`).
/// Processes 32 rows (`8` Wave16s × 4 rows) per cube across up to 4 active tokens per tile pass, reusing every weight load
/// across tokens and emitting `(act_q8_qs, act_q8_scales)` directly with zero intermediate FP32 round-trip.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_gate_up_swiglu_uprog24_tiled_dp4a_kernel(
    gate_hi: &[Vector<u32, Const<2>>],
    gate_lo: &[Vector<u32, Const<2>>],
    gate_sc: &[u32],
    up_hi: &[Vector<u32, Const<2>>],
    up_lo: &[Vector<u32, Const<2>>],
    up_sc: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    tile_meta: &[u32],
    tile_count: &[u32],
    act_q8_qs: &mut [u32],
    act_q8_scales: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride_v2: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] use_oai: bool,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let lane = tid % 16usize;
    let wave = tid / 16usize;
    let dff_u = d_ff as usize;
    let row0 = (CUBE_POS_X as usize) * 32usize + wave * 2usize;
    let row1 = row0 + 1usize;
    let has_r1 = row1 < dff_u;
    let rq = row0 / 4usize;
    let sc_sh0 = ((row0 % 4usize) * 8usize) as u32;
    let sc_sh1 = sc_sh0 + 8u32;

    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 32usize;
    let dff_blocks = dff_u / 32usize;

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride_v2 as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let r0_off = row0 * bpr;
    let r1_off = if has_r1 { row1 * bpr } else { r0_off };
    let ones = 0x0101_0101i32;

    let mut sh_fwht = Shared::<[f32]>::new_slice(128usize);
    let mut sh_amax = Shared::<[f32]>::new_slice(8usize);

    let mut t_off = 0usize;
    while t_off < cnt {
        let tok0 = tile_meta[tm + 2usize + t_off * 2usize] as usize;
        let tok1 = if t_off + 1usize < cnt {
            tile_meta[tm + 2usize + (t_off + 1usize) * 2usize] as usize
        } else {
            tok0
        };
        let tok2 = if t_off + 2usize < cnt {
            tile_meta[tm + 2usize + (t_off + 2usize) * 2usize] as usize
        } else {
            tok0
        };
        let tok3 = if t_off + 3usize < cnt {
            tile_meta[tm + 2usize + (t_off + 3usize) * 2usize] as usize
        } else {
            tok0
        };

        let xb0_base = tok0 * bpr;
        let xb1_base = tok1 * bpr;
        let xb2_base = tok2 * bpr;
        let xb3_base = tok3 * bpr;

        let mut g0_0 = 0.0f32;
        let mut g0_1 = 0.0f32;
        let mut g0_2 = 0.0f32;
        let mut g0_3 = 0.0f32;
        let mut g1_0 = 0.0f32;
        let mut g1_1 = 0.0f32;
        let mut g1_2 = 0.0f32;
        let mut g1_3 = 0.0f32;
        let mut u0_0 = 0.0f32;
        let mut u0_1 = 0.0f32;
        let mut u0_2 = 0.0f32;
        let mut u0_3 = 0.0f32;
        let mut u1_0 = 0.0f32;
        let mut u1_1 = 0.0f32;
        let mut u1_2 = 0.0f32;
        let mut u1_3 = 0.0f32;

        if row0 < dff_u {
            let mut b_idx = lane;
            while b_idx < bpr {
                let g_sp = gate_sc[sc_base + rq * bpr + b_idx];
                let u_sp = up_sc[sc_base + rq * bpr + b_idx];
                let gs0 = unpack_ue5m3(g_sp >> sc_sh0);
                let gs1 = unpack_ue5m3(g_sp >> sc_sh1);
                let us0 = unpack_ue5m3(u_sp >> sc_sh0);
                let us1 = unpack_ue5m3(u_sp >> sc_sh1);

                let xq0a = x_q8_qs[(xb0_base + b_idx) * 2usize];
                let xq0b = x_q8_qs[(xb0_base + b_idx) * 2usize + 1usize];
                let xd0 = x_q8_scales[xb0_base + b_idx];
                let xq1a = x_q8_qs[(xb1_base + b_idx) * 2usize];
                let xq1b = x_q8_qs[(xb1_base + b_idx) * 2usize + 1usize];
                let xd1 = x_q8_scales[xb1_base + b_idx];
                let xq2a = x_q8_qs[(xb2_base + b_idx) * 2usize];
                let xq2b = x_q8_qs[(xb2_base + b_idx) * 2usize + 1usize];
                let xd2 = x_q8_scales[xb2_base + b_idx];
                let xq3a = x_q8_qs[(xb3_base + b_idx) * 2usize];
                let xq3b = x_q8_qs[(xb3_base + b_idx) * 2usize + 1usize];
                let xd3 = x_q8_scales[xb3_base + b_idx];

                let mut sx0 = 0i32;
                let mut sx1 = 0i32;
                let mut sx2 = 0i32;
                let mut sx3 = 0i32;
                #[unroll]
                for k4 in 0..4usize {
                    sx0 = dp4a(ones, i32::reinterpret(xq0a.extract(k4)), sx0);
                    sx0 = dp4a(ones, i32::reinterpret(xq0b.extract(k4)), sx0);
                    sx1 = dp4a(ones, i32::reinterpret(xq1a.extract(k4)), sx1);
                    sx1 = dp4a(ones, i32::reinterpret(xq1b.extract(k4)), sx1);
                    sx2 = dp4a(ones, i32::reinterpret(xq2a.extract(k4)), sx2);
                    sx2 = dp4a(ones, i32::reinterpret(xq2b.extract(k4)), sx2);
                    sx3 = dp4a(ones, i32::reinterpret(xq3a.extract(k4)), sx3);
                    sx3 = dp4a(ones, i32::reinterpret(xq3b.extract(k4)), sx3);
                }
                let xb0 = 7.5f32 * f32::cast_from(sx0);
                let xb1 = 7.5f32 * f32::cast_from(sx1);
                let xb2 = 7.5f32 * f32::cast_from(sx2);
                let xb3 = 7.5f32 * f32::cast_from(sx3);

                // Gate rows 0, 1
                {
                    let gh0 = gate_hi[bp_base + r0_off + b_idx];
                    let gl0 = gate_lo[bp_base + r0_off + b_idx];
                    let gh1 = gate_hi[bp_base + r1_off + b_idx];
                    let gl1 = gate_lo[bp_base + r1_off + b_idx];
                    let mut dg0 = 0i32;
                    let mut dg1 = 0i32;
                    let mut dg2 = 0i32;
                    let mut dg3 = 0i32;
                    let mut dh0 = 0i32;
                    let mut dh1 = 0i32;
                    let mut dh2 = 0i32;
                    let mut dh3 = 0i32;
                    #[unroll]
                    for half in 0..2usize {
                        let h0 = gh0.extract(half);
                        let l0 = gl0.extract(half);
                        let h1 = gh1.extract(half);
                        let l1 = gl1.extract(half);
                        let xv0 = if half == 0usize { xq0a } else { xq0b };
                        let xv1 = if half == 0usize { xq1a } else { xq1b };
                        let xv2 = if half == 0usize { xq2a } else { xq2b };
                        let xv3 = if half == 0usize { xq3a } else { xq3b };
                        #[unroll]
                        for k4 in 0..4usize {
                            let sh8 = (k4 * 8usize) as u32;
                            let w0 = uprog24_u8x4(h0 >> sh8, l0 >> sh8);
                            let w1 = uprog24_u8x4(h1 >> sh8, l1 >> sh8);
                            let xw0 = i32::reinterpret(xv0.extract(k4));
                            let xw1 = i32::reinterpret(xv1.extract(k4));
                            let xw2 = i32::reinterpret(xv2.extract(k4));
                            let xw3 = i32::reinterpret(xv3.extract(k4));
                            dg0 = dp4a(w0, xw0, dg0);
                            dg1 = dp4a(w0, xw1, dg1);
                            dg2 = dp4a(w0, xw2, dg2);
                            dg3 = dp4a(w0, xw3, dg3);
                            dh0 = dp4a(w1, xw0, dh0);
                            dh1 = dp4a(w1, xw1, dh1);
                            dh2 = dp4a(w1, xw2, dh2);
                            dh3 = dp4a(w1, xw3, dh3);
                        }
                    }
                    g0_0 = fma(gs0 * xd0, f32::cast_from(dg0) - xb0, g0_0);
                    g0_1 = fma(gs0 * xd1, f32::cast_from(dg1) - xb1, g0_1);
                    g0_2 = fma(gs0 * xd2, f32::cast_from(dg2) - xb2, g0_2);
                    g0_3 = fma(gs0 * xd3, f32::cast_from(dg3) - xb3, g0_3);
                    g1_0 = fma(gs1 * xd0, f32::cast_from(dh0) - xb0, g1_0);
                    g1_1 = fma(gs1 * xd1, f32::cast_from(dh1) - xb1, g1_1);
                    g1_2 = fma(gs1 * xd2, f32::cast_from(dh2) - xb2, g1_2);
                    g1_3 = fma(gs1 * xd3, f32::cast_from(dh3) - xb3, g1_3);
                }

                // Up rows 0, 1
                {
                    let uh0 = up_hi[bp_base + r0_off + b_idx];
                    let ul0 = up_lo[bp_base + r0_off + b_idx];
                    let uh1 = up_hi[bp_base + r1_off + b_idx];
                    let ul1 = up_lo[bp_base + r1_off + b_idx];
                    let mut du0 = 0i32;
                    let mut du1 = 0i32;
                    let mut du2 = 0i32;
                    let mut du3 = 0i32;
                    let mut dv0 = 0i32;
                    let mut dv1 = 0i32;
                    let mut dv2 = 0i32;
                    let mut dv3 = 0i32;
                    #[unroll]
                    for half in 0..2usize {
                        let h0 = uh0.extract(half);
                        let l0 = ul0.extract(half);
                        let h1 = uh1.extract(half);
                        let l1 = ul1.extract(half);
                        let xv0 = if half == 0usize { xq0a } else { xq0b };
                        let xv1 = if half == 0usize { xq1a } else { xq1b };
                        let xv2 = if half == 0usize { xq2a } else { xq2b };
                        let xv3 = if half == 0usize { xq3a } else { xq3b };
                        #[unroll]
                        for k4 in 0..4usize {
                            let sh8 = (k4 * 8usize) as u32;
                            let w0 = uprog24_u8x4(h0 >> sh8, l0 >> sh8);
                            let w1 = uprog24_u8x4(h1 >> sh8, l1 >> sh8);
                            let xw0 = i32::reinterpret(xv0.extract(k4));
                            let xw1 = i32::reinterpret(xv1.extract(k4));
                            let xw2 = i32::reinterpret(xv2.extract(k4));
                            let xw3 = i32::reinterpret(xv3.extract(k4));
                            du0 = dp4a(w0, xw0, du0);
                            du1 = dp4a(w0, xw1, du1);
                            du2 = dp4a(w0, xw2, du2);
                            du3 = dp4a(w0, xw3, du3);
                            dv0 = dp4a(w1, xw0, dv0);
                            dv1 = dp4a(w1, xw1, dv1);
                            dv2 = dp4a(w1, xw2, dv2);
                            dv3 = dp4a(w1, xw3, dv3);
                        }
                    }
                    u0_0 = fma(us0 * xd0, f32::cast_from(du0) - xb0, u0_0);
                    u0_1 = fma(us0 * xd1, f32::cast_from(du1) - xb1, u0_1);
                    u0_2 = fma(us0 * xd2, f32::cast_from(du2) - xb2, u0_2);
                    u0_3 = fma(us0 * xd3, f32::cast_from(du3) - xb3, u0_3);
                    u1_0 = fma(us1 * xd0, f32::cast_from(dv0) - xb0, u1_0);
                    u1_1 = fma(us1 * xd1, f32::cast_from(dv1) - xb1, u1_1);
                    u1_2 = fma(us1 * xd2, f32::cast_from(dv2) - xb2, u1_2);
                    u1_3 = fma(us1 * xd3, f32::cast_from(dv3) - xb3, u1_3);
                }

                b_idx += 16usize;
            }
        }

        let sg0_0 = shuffle_sum_16(g0_0);
        let sg0_1 = shuffle_sum_16(g0_1);
        let sg0_2 = shuffle_sum_16(g0_2);
        let sg0_3 = shuffle_sum_16(g0_3);
        let sg1_0 = shuffle_sum_16(g1_0);
        let sg1_1 = shuffle_sum_16(g1_1);
        let sg1_2 = shuffle_sum_16(g1_2);
        let sg1_3 = shuffle_sum_16(g1_3);
        let su0_0 = shuffle_sum_16(u0_0);
        let su0_1 = shuffle_sum_16(u0_1);
        let su0_2 = shuffle_sum_16(u0_2);
        let su0_3 = shuffle_sum_16(u0_3);
        let su1_0 = shuffle_sum_16(u1_0);
        let su1_1 = shuffle_sum_16(u1_1);
        let su1_2 = shuffle_sum_16(u1_2);
        let su1_3 = shuffle_sum_16(u1_3);

        if lane == 0usize {
            let valid0 = row0 < dff_u;
            let dst0 = wave * 2usize;
            sh_fwht[dst0] = if valid0 {
                swiglu_act_val(sg0_0, su0_0, alpha, limit, use_oai)
            } else {
                0.0f32
            };
            sh_fwht[32usize + dst0] = if valid0 {
                swiglu_act_val(sg0_1, su0_1, alpha, limit, use_oai)
            } else {
                0.0f32
            };
            sh_fwht[64usize + dst0] = if valid0 {
                swiglu_act_val(sg0_2, su0_2, alpha, limit, use_oai)
            } else {
                0.0f32
            };
            sh_fwht[96usize + dst0] = if valid0 {
                swiglu_act_val(sg0_3, su0_3, alpha, limit, use_oai)
            } else {
                0.0f32
            };

            let dst1 = dst0 + 1usize;
            sh_fwht[dst1] = if has_r1 {
                swiglu_act_val(sg1_0, su1_0, alpha, limit, use_oai)
            } else {
                0.0f32
            };
            sh_fwht[32usize + dst1] = if has_r1 {
                swiglu_act_val(sg1_1, su1_1, alpha, limit, use_oai)
            } else {
                0.0f32
            };
            sh_fwht[64usize + dst1] = if has_r1 {
                swiglu_act_val(sg1_2, su1_2, alpha, limit, use_oai)
            } else {
                0.0f32
            };
            sh_fwht[96usize + dst1] = if has_r1 {
                swiglu_act_val(sg1_3, su1_3, alpha, limit, use_oai)
            } else {
                0.0f32
            };
        }
        sync_cube();

        // First 128 threads (8 uniform 16-lane waves) compute 4 parallel 32-point FWHT + Q8_1 blocks.
        let mut fw = 0.0f32;
        if tid < 128usize {
            let l32 = (tid % 32usize) as u32;
            let mut v = sh_fwht[tid];
            let p1 = plane_shuffle_xor(v, 1u32);
            v = select((l32 & 1u32) != 0u32, p1 - v, v + p1);
            let p2 = plane_shuffle_xor(v, 2u32);
            v = select((l32 & 2u32) != 0u32, p2 - v, v + p2);
            let p4 = plane_shuffle_xor(v, 4u32);
            v = select((l32 & 4u32) != 0u32, p4 - v, v + p4);
            let p8 = plane_shuffle_xor(v, 8u32);
            v = select((l32 & 8u32) != 0u32, p8 - v, v + p8);
            sh_fwht[tid] = v;
            fw = v;
        }
        sync_cube();

        let mut v16 = 0.0f32;
        if tid < 128usize {
            let j = tid / 32usize;
            let l32 = (tid % 32usize) as u32;
            let v_peer = sh_fwht[j * 32usize + ((l32 as usize) ^ 16usize)];
            v16 = select((l32 & 16u32) != 0u32, v_peer - fw, fw + v_peer) * 0.176_776_7_f32;
            let mut amax = f32::abs(v16);
            amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
            if lane == 0usize {
                sh_amax[wave] = amax;
            }
        }
        sync_cube();

        if tid < 128usize {
            let j = tid / 32usize;
            let l32 = (tid % 32usize) as u32;
            let bmax = f32::max(sh_amax[j * 2usize], sh_amax[j * 2usize + 1usize]);
            let d = bmax / 127.0f32;
            let inv_d = select(bmax > 0.0f32, 127.0f32 / bmax, 0.0f32);
            let q = i32::cast_from(f32::clamp(f32::round(v16 * inv_d), -127.0f32, 127.0f32));
            let b0 = u32::reinterpret(q) & 0xFFu32;
            let b1 = plane_shuffle_xor(b0, 1u32);
            let pair = b0 | (b1 << 8u32);
            let pair_hi = plane_shuffle_xor(pair, 2u32);

            if t_off + j < cnt {
                let tok_j = tile_meta[tm + 2usize + (t_off + j) * 2usize] as usize;
                let sl_j = tile_meta[tm + 3usize + (t_off + j) * 2usize] as usize;
                let out_blk = (tok_j * ku + sl_j) * dff_blocks + (CUBE_POS_X as usize);
                if l32 == 0u32 {
                    act_q8_scales[out_blk] = d;
                }
                if (l32 % 4u32) == 0u32 {
                    act_q8_qs[out_blk * 8usize + (l32 as usize) / 4usize] =
                        pair | (pair_hi << 16u32);
                }
            }
        }
        sync_cube();

        t_off += 4usize;
    }
}

/// Expert-tiled `dp4a` Stage 2 (`down` unweighted into `slot_out`) for `U_PROG24` MoE prefill/verify (`batch >= 2`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_down_uprog24_tiled_dp4a_kernel(
    down_hi: &[Vector<u32, Const<2>>],
    down_lo: &[Vector<u32, Const<2>>],
    down_sc: &[u32],
    act_q8_qs: &[Vector<u32, Const<4>>],
    act_q8_scales: &[f32],
    tile_meta: &[u32],
    tile_count: &[u32],
    slot_out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride_v2: u32,
    sc_exp_stride: u32,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let lane = tid % 16usize;
    let wave = tid / 16usize;
    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 32usize;

    let row0 = (CUBE_POS_X as usize) * 16usize + wave * 2usize;
    let row1 = row0 + 1usize;
    let has_r1 = row1 < h_u;
    let rq = row0 / 4usize;
    let sc_sh0 = ((row0 % 4usize) * 8usize) as u32;
    let sc_sh1 = sc_sh0 + 8u32;

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride_v2 as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let r0_off = row0 * bpr;
    let r1_off = if has_r1 { row1 * bpr } else { r0_off };
    let ones = 0x0101_0101i32;

    let mut t_off = 0usize;
    while t_off < cnt {
        let tok0 = tile_meta[tm + 2usize + t_off * 2usize] as usize;
        let sl0 = tile_meta[tm + 3usize + t_off * 2usize] as usize;
        let has1 = t_off + 1usize < cnt;
        let has2 = t_off + 2usize < cnt;
        let has3 = t_off + 3usize < cnt;
        let slot0_idx = tok0 * ku + sl0;
        let slot1_idx = if has1 {
            (tile_meta[tm + 2usize + (t_off + 1usize) * 2usize] as usize) * ku
                + (tile_meta[tm + 3usize + (t_off + 1usize) * 2usize] as usize)
        } else {
            slot0_idx
        };
        let slot2_idx = if has2 {
            (tile_meta[tm + 2usize + (t_off + 2usize) * 2usize] as usize) * ku
                + (tile_meta[tm + 3usize + (t_off + 2usize) * 2usize] as usize)
        } else {
            slot0_idx
        };
        let slot3_idx = if has3 {
            (tile_meta[tm + 2usize + (t_off + 3usize) * 2usize] as usize) * ku
                + (tile_meta[tm + 3usize + (t_off + 3usize) * 2usize] as usize)
        } else {
            slot0_idx
        };

        let ab0_base = slot0_idx * bpr;
        let ab1_base = slot1_idx * bpr;
        let ab2_base = slot2_idx * bpr;
        let ab3_base = slot3_idx * bpr;

        let mut a0_0 = 0.0f32;
        let mut a0_1 = 0.0f32;
        let mut a0_2 = 0.0f32;
        let mut a0_3 = 0.0f32;
        let mut a1_0 = 0.0f32;
        let mut a1_1 = 0.0f32;
        let mut a1_2 = 0.0f32;
        let mut a1_3 = 0.0f32;

        if row0 < h_u {
            let mut b_idx = lane;
            while b_idx < bpr {
                let sp = down_sc[sc_base + rq * bpr + b_idx];
                let s0 = unpack_ue5m3(sp >> sc_sh0);
                let s1 = unpack_ue5m3(sp >> sc_sh1);

                let hv0 = down_hi[bp_base + r0_off + b_idx];
                let lv0 = down_lo[bp_base + r0_off + b_idx];
                let hv1 = down_hi[bp_base + r1_off + b_idx];
                let lv1 = down_lo[bp_base + r1_off + b_idx];

                let xq0a = act_q8_qs[(ab0_base + b_idx) * 2usize];
                let xq0b = act_q8_qs[(ab0_base + b_idx) * 2usize + 1usize];
                let xd0 = act_q8_scales[ab0_base + b_idx];
                let xq1a = act_q8_qs[(ab1_base + b_idx) * 2usize];
                let xq1b = act_q8_qs[(ab1_base + b_idx) * 2usize + 1usize];
                let xd1 = act_q8_scales[ab1_base + b_idx];
                let xq2a = act_q8_qs[(ab2_base + b_idx) * 2usize];
                let xq2b = act_q8_qs[(ab2_base + b_idx) * 2usize + 1usize];
                let xd2 = act_q8_scales[ab2_base + b_idx];
                let xq3a = act_q8_qs[(ab3_base + b_idx) * 2usize];
                let xq3b = act_q8_qs[(ab3_base + b_idx) * 2usize + 1usize];
                let xd3 = act_q8_scales[ab3_base + b_idx];

                let mut sx0 = 0i32;
                let mut sx1 = 0i32;
                let mut sx2 = 0i32;
                let mut sx3 = 0i32;
                let mut d0_0 = 0i32;
                let mut d0_1 = 0i32;
                let mut d0_2 = 0i32;
                let mut d0_3 = 0i32;
                let mut d1_0 = 0i32;
                let mut d1_1 = 0i32;
                let mut d1_2 = 0i32;
                let mut d1_3 = 0i32;

                #[unroll]
                for half in 0..2usize {
                    let h0 = hv0.extract(half);
                    let l0 = lv0.extract(half);
                    let h1 = hv1.extract(half);
                    let l1 = lv1.extract(half);
                    let xv0 = if half == 0usize { xq0a } else { xq0b };
                    let xv1 = if half == 0usize { xq1a } else { xq1b };
                    let xv2 = if half == 0usize { xq2a } else { xq2b };
                    let xv3 = if half == 0usize { xq3a } else { xq3b };
                    #[unroll]
                    for k4 in 0..4usize {
                        let sh8 = (k4 * 8usize) as u32;
                        let w0 = uprog24_u8x4(h0 >> sh8, l0 >> sh8);
                        let w1 = uprog24_u8x4(h1 >> sh8, l1 >> sh8);
                        let xw0 = i32::reinterpret(xv0.extract(k4));
                        let xw1 = i32::reinterpret(xv1.extract(k4));
                        let xw2 = i32::reinterpret(xv2.extract(k4));
                        let xw3 = i32::reinterpret(xv3.extract(k4));
                        sx0 = dp4a(ones, xw0, sx0);
                        sx1 = dp4a(ones, xw1, sx1);
                        sx2 = dp4a(ones, xw2, sx2);
                        sx3 = dp4a(ones, xw3, sx3);
                        d0_0 = dp4a(w0, xw0, d0_0);
                        d0_1 = dp4a(w0, xw1, d0_1);
                        d0_2 = dp4a(w0, xw2, d0_2);
                        d0_3 = dp4a(w0, xw3, d0_3);
                        d1_0 = dp4a(w1, xw0, d1_0);
                        d1_1 = dp4a(w1, xw1, d1_1);
                        d1_2 = dp4a(w1, xw2, d1_2);
                        d1_3 = dp4a(w1, xw3, d1_3);
                    }
                }
                let xb0 = 7.5f32 * f32::cast_from(sx0);
                let xb1 = 7.5f32 * f32::cast_from(sx1);
                let xb2 = 7.5f32 * f32::cast_from(sx2);
                let xb3 = 7.5f32 * f32::cast_from(sx3);
                a0_0 = fma(s0 * xd0, f32::cast_from(d0_0) - xb0, a0_0);
                a0_1 = fma(s0 * xd1, f32::cast_from(d0_1) - xb1, a0_1);
                a0_2 = fma(s0 * xd2, f32::cast_from(d0_2) - xb2, a0_2);
                a0_3 = fma(s0 * xd3, f32::cast_from(d0_3) - xb3, a0_3);
                a1_0 = fma(s1 * xd0, f32::cast_from(d1_0) - xb0, a1_0);
                a1_1 = fma(s1 * xd1, f32::cast_from(d1_1) - xb1, a1_1);
                a1_2 = fma(s1 * xd2, f32::cast_from(d1_2) - xb2, a1_2);
                a1_3 = fma(s1 * xd3, f32::cast_from(d1_3) - xb3, a1_3);
                b_idx += 16usize;
            }
        }

        let r0_0 = shuffle_sum_16(a0_0);
        let r0_1 = shuffle_sum_16(a0_1);
        let r0_2 = shuffle_sum_16(a0_2);
        let r0_3 = shuffle_sum_16(a0_3);
        let r1_0 = shuffle_sum_16(a1_0);
        let r1_1 = shuffle_sum_16(a1_1);
        let r1_2 = shuffle_sum_16(a1_2);
        let r1_3 = shuffle_sum_16(a1_3);
        if lane == 0usize && row0 < h_u {
            let b0 = slot0_idx * h_u + row0;
            slot_out[b0] = r0_0;
            if has_r1 {
                slot_out[b0 + 1usize] = r1_0;
            }
            if has1 {
                let b1 = slot1_idx * h_u + row0;
                slot_out[b1] = r0_1;
                if has_r1 {
                    slot_out[b1 + 1usize] = r1_1;
                }
            }
            if has2 {
                let b2 = slot2_idx * h_u + row0;
                slot_out[b2] = r0_2;
                if has_r1 {
                    slot_out[b2 + 1usize] = r1_2;
                }
            }
            if has3 {
                let b3 = slot3_idx * h_u + row0;
                slot_out[b3] = r0_3;
                if has_r1 {
                    slot_out[b3 + 1usize] = r1_3;
                }
            }
        }
        t_off += 4usize;
    }
}

/// Self-draft `2.25 bpw` (`plane_hi` only) `dp4a` Stage 1 (`gate` & `up` + `SwiGLU` + `FWHT_32` + `Q8_1`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_gate_up_swiglu_uprog24_draft_w16_dp4a_kernel(
    gate_hi: &[Vector<u32, Const<2>>],
    gate_sc: &[u32],
    up_hi: &[Vector<u32, Const<2>>],
    up_sc: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    top_idx: &[u32],
    act_q8_qs: &mut [u32],
    act_q8_scales: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride_v2: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] use_oai: bool,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 16usize;
    let wave = tid / 16usize;
    let rq = (CUBE_POS_X as usize) * 8usize + wave;
    let slot = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;

    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 32usize;
    let row0 = rq * 4usize;

    let mut sh_fwht = Shared::<[f32]>::new_slice(32usize);
    let mut sh_amax = Shared::<[f32]>::new_slice(2usize);

    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut g2 = 0.0f32;
    let mut g3 = 0.0f32;
    let mut u0 = 0.0f32;
    let mut u1 = 0.0f32;
    let mut u2 = 0.0f32;
    let mut u3 = 0.0f32;

    if row0 < dff_u {
        let exp_id = top_idx[t * ku + slot] as usize;
        let bp_base = exp_id * (bp_exp_stride_v2 as usize);
        let sc_base = exp_id * (sc_exp_stride as usize);
        let x_blk_base = t * bpr;

        let r0_off = row0 * bpr;
        let r1_off = if row0 + 1usize < dff_u {
            (row0 + 1usize) * bpr
        } else {
            r0_off
        };
        let r2_off = if row0 + 2usize < dff_u {
            (row0 + 2usize) * bpr
        } else {
            r0_off
        };
        let r3_off = if row0 + 3usize < dff_u {
            (row0 + 3usize) * bpr
        } else {
            r0_off
        };
        let ones = 0x0101_0101i32;

        let mut b_idx = lane;
        while b_idx < bpr {
            let g_sp = gate_sc[sc_base + rq * bpr + b_idx];
            let u_sp = up_sc[sc_base + rq * bpr + b_idx];
            let gs0 = unpack_ue5m3(g_sp);
            let gs1 = unpack_ue5m3(g_sp >> 8u32);
            let gs2 = unpack_ue5m3(g_sp >> 16u32);
            let gs3 = unpack_ue5m3(g_sp >> 24u32);
            let us0 = unpack_ue5m3(u_sp);
            let us1 = unpack_ue5m3(u_sp >> 8u32);
            let us2 = unpack_ue5m3(u_sp >> 16u32);
            let us3 = unpack_ue5m3(u_sp >> 24u32);

            let xb = x_blk_base + b_idx;
            let xq0 = x_q8_qs[xb * 2usize];
            let xq1 = x_q8_qs[xb * 2usize + 1usize];
            let xd = x_q8_scales[xb];

            let mut sx_i = 0i32;
            #[unroll]
            for k4 in 0..4usize {
                sx_i = dp4a(ones, i32::reinterpret(xq0.extract(k4)), sx_i);
                sx_i = dp4a(ones, i32::reinterpret(xq1.extract(k4)), sx_i);
            }
            let x_bias = 6.0f32 * f32::cast_from(sx_i);

            // Gate rows 0, 1
            {
                let gh0 = gate_hi[bp_base + r0_off + b_idx];
                let gh1 = gate_hi[bp_base + r1_off + b_idx];
                let mut d0 = 0i32;
                let mut d1 = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let h0 = gh0.extract(half);
                    let h1 = gh1.extract(half);
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh8 = (k4 * 8usize) as u32;
                        d0 = dp4a(uprog24_draft_u8x4(h0 >> sh8), xw, d0);
                        d1 = dp4a(uprog24_draft_u8x4(h1 >> sh8), xw, d1);
                    }
                }
                g0 = fma(gs0 * xd, f32::cast_from(d0) - x_bias, g0);
                g1 = fma(gs1 * xd, f32::cast_from(d1) - x_bias, g1);
            }
            // Gate rows 2, 3
            {
                let gh2 = gate_hi[bp_base + r2_off + b_idx];
                let gh3 = gate_hi[bp_base + r3_off + b_idx];
                let mut d2 = 0i32;
                let mut d3 = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let h2 = gh2.extract(half);
                    let h3 = gh3.extract(half);
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh8 = (k4 * 8usize) as u32;
                        d2 = dp4a(uprog24_draft_u8x4(h2 >> sh8), xw, d2);
                        d3 = dp4a(uprog24_draft_u8x4(h3 >> sh8), xw, d3);
                    }
                }
                g2 = fma(gs2 * xd, f32::cast_from(d2) - x_bias, g2);
                g3 = fma(gs3 * xd, f32::cast_from(d3) - x_bias, g3);
            }
            // Up rows 0, 1
            {
                let uh0 = up_hi[bp_base + r0_off + b_idx];
                let uh1 = up_hi[bp_base + r1_off + b_idx];
                let mut d0 = 0i32;
                let mut d1 = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let h0 = uh0.extract(half);
                    let h1 = uh1.extract(half);
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh8 = (k4 * 8usize) as u32;
                        d0 = dp4a(uprog24_draft_u8x4(h0 >> sh8), xw, d0);
                        d1 = dp4a(uprog24_draft_u8x4(h1 >> sh8), xw, d1);
                    }
                }
                u0 = fma(us0 * xd, f32::cast_from(d0) - x_bias, u0);
                u1 = fma(us1 * xd, f32::cast_from(d1) - x_bias, u1);
            }
            // Up rows 2, 3
            {
                let uh2 = up_hi[bp_base + r2_off + b_idx];
                let uh3 = up_hi[bp_base + r3_off + b_idx];
                let mut d2 = 0i32;
                let mut d3 = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let h2 = uh2.extract(half);
                    let h3 = uh3.extract(half);
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh8 = (k4 * 8usize) as u32;
                        d2 = dp4a(uprog24_draft_u8x4(h2 >> sh8), xw, d2);
                        d3 = dp4a(uprog24_draft_u8x4(h3 >> sh8), xw, d3);
                    }
                }
                u2 = fma(us2 * xd, f32::cast_from(d2) - x_bias, u2);
                u3 = fma(us3 * xd, f32::cast_from(d3) - x_bias, u3);
            }

            b_idx += 16usize;
        }
    }

    let sg0 = shuffle_sum_16(g0);
    let sg1 = shuffle_sum_16(g1);
    let sg2 = shuffle_sum_16(g2);
    let sg3 = shuffle_sum_16(g3);
    let su0 = shuffle_sum_16(u0);
    let su1 = shuffle_sum_16(u1);
    let su2 = shuffle_sum_16(u2);
    let su3 = shuffle_sum_16(u3);
    if lane == 0usize {
        let f_base = wave * 4usize;
        sh_fwht[f_base] = if row0 < dff_u {
            swiglu_act_val(sg0, su0, alpha, limit, use_oai)
        } else {
            0.0f32
        };
        sh_fwht[f_base + 1usize] = if row0 + 1usize < dff_u {
            swiglu_act_val(sg1, su1, alpha, limit, use_oai)
        } else {
            0.0f32
        };
        sh_fwht[f_base + 2usize] = if row0 + 2usize < dff_u {
            swiglu_act_val(sg2, su2, alpha, limit, use_oai)
        } else {
            0.0f32
        };
        sh_fwht[f_base + 3usize] = if row0 + 3usize < dff_u {
            swiglu_act_val(sg3, su3, alpha, limit, use_oai)
        } else {
            0.0f32
        };
    }
    sync_cube();
    if tid < 32usize {
        let mut v = sh_fwht[tid];
        let p1 = plane_shuffle_xor(v, 1u32);
        v = select((tid & 1usize) != 0usize, p1 - v, v + p1);
        let p2 = plane_shuffle_xor(v, 2u32);
        v = select((tid & 2usize) != 0usize, p2 - v, v + p2);
        let p4 = plane_shuffle_xor(v, 4u32);
        v = select((tid & 4usize) != 0usize, p4 - v, v + p4);
        let p8 = plane_shuffle_xor(v, 8u32);
        v = select((tid & 8usize) != 0usize, p8 - v, v + p8);
        sh_fwht[tid] = v;
    }
    sync_cube();
    let res = if tid < 32usize {
        let v_self = sh_fwht[tid];
        let v_peer = sh_fwht[tid ^ 16usize];
        select((tid & 16usize) != 0usize, v_peer - v_self, v_self + v_peer) * 0.176_776_7_f32
    } else {
        0.0f32
    };
    let mut amax = f32::abs(res);
    amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
    if lane == 0usize && wave < 2usize {
        sh_amax[wave] = amax;
    }
    sync_cube();
    if tid < 32usize {
        let bmax = f32::max(sh_amax[0usize], sh_amax[1usize]);
        let d = bmax / 127.0f32;
        let inv_d = select(bmax > 0.0f32, 127.0f32 / bmax, 0.0f32);
        let q = i32::cast_from(f32::clamp(f32::round(res * inv_d), -127.0f32, 127.0f32));
        let b0 = u32::reinterpret(q) & 0xFFu32;
        let b1 = plane_shuffle_xor(b0, 1u32);
        let pair = b0 | (b1 << 8u32);
        let pair_hi = plane_shuffle_xor(pair, 2u32);
        let out_blk = (t * ku + slot) * (dff_u / 32usize) + (CUBE_POS_X as usize);
        if tid == 0usize {
            act_q8_scales[out_blk] = d;
        }
        if (tid % 4usize) == 0usize {
            act_q8_qs[out_blk * 8usize + tid / 4usize] = pair | (pair_hi << 16u32);
        }
    }
}

/// Self-draft `2.25 bpw` (`plane_hi` only) `dp4a` Stage 2 (`down` weighted across `k_used` slots).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_down_weighted_uprog24_draft_w16_dp4a_kernel(
    down_hi: &[Vector<u32, Const<2>>],
    down_sc: &[u32],
    act_q8_qs: &[Vector<u32, Const<4>>],
    act_q8_scales: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    shared_gate: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride_v2: u32,
    sc_exp_stride: u32,
    #[comptime] has_shared: bool,
    #[comptime] has_shared_gate: bool,
) {
    let tid = UNIT_POS_X as usize;
    let sub16 = tid / 16usize;
    let lane = tid % 16usize;
    let n_sub16 = (CUBE_DIM_X as usize) / 16usize;
    let row0 = ((CUBE_POS_X as usize) * n_sub16 + sub16) * 2usize;
    let row1 = row0 + 1usize;
    let t = CUBE_POS_Y as usize;

    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 32usize;

    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;

    if row0 < h_u {
        let r1 = if row1 < h_u { row1 } else { row0 };
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let rq = row0 / 4usize;
        let sh_lo = ((row0 % 4usize) * 8usize) as u32;
        let ones = 0x0101_0101i32;

        let total_blocks = ku * bpr;
        let mut idx = lane;
        while idx < total_blocks {
            let slot = idx / bpr;
            let w_exp = top_w[t * ku + slot];
            if w_exp > 0.0f32 {
                let b_idx = idx - slot * bpr;
                let exp_id = top_idx[t * ku + slot] as usize;
                let bp_base = exp_id * (bp_exp_stride_v2 as usize);
                let sc_base = exp_id * (sc_exp_stride as usize);
                let a_blk = (t * ku + slot) * bpr + b_idx;

                let sp = down_sc[sc_base + rq * bpr + b_idx];
                let ws0 = w_exp * unpack_ue5m3(sp >> sh_lo);
                let ws1 = w_exp * unpack_ue5m3(sp >> (sh_lo + 8u32));

                let xq0 = act_q8_qs[a_blk * 2usize];
                let xq1 = act_q8_qs[a_blk * 2usize + 1usize];
                let xd = act_q8_scales[a_blk];

                let hv0 = down_hi[bp_base + o0 + b_idx];
                let hv1 = down_hi[bp_base + o1 + b_idx];

                let mut d0 = 0i32;
                let mut d1 = 0i32;
                let mut sx_i = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let h0 = hv0.extract(half);
                    let h1 = hv1.extract(half);
                    let xv = if half == 0usize { xq0 } else { xq1 };
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh8 = (k4 * 8usize) as u32;
                        sx_i = dp4a(ones, xw, sx_i);
                        d0 = dp4a(uprog24_draft_u8x4(h0 >> sh8), xw, d0);
                        d1 = dp4a(uprog24_draft_u8x4(h1 >> sh8), xw, d1);
                    }
                }
                let x_bias = 6.0f32 * f32::cast_from(sx_i);
                total0 = fma(ws0 * xd, f32::cast_from(d0) - x_bias, total0);
                total1 = fma(ws1 * xd, f32::cast_from(d1) - x_bias, total1);
            }
            idx += 16usize;
        }
    }

    let r0 = shuffle_sum_16(total0);
    let r1 = shuffle_sum_16(total1);
    if lane == 0usize && row0 < h_u {
        let out_off = t * h_u + row0;
        let sg = if has_shared && has_shared_gate {
            1.0f32 / (1.0f32 + f32::exp(-shared_gate[t]))
        } else {
            f32::new(1.0f32)
        };
        out[out_off] = if has_shared {
            r0 + shared_out[out_off] * sg
        } else {
            r0
        };
        if row1 < h_u {
            out[out_off + 1usize] = if has_shared {
                r1 + shared_out[out_off + 1usize] * sg
            } else {
                r1
            };
        }
    }
}

/// Stage 1 for `U_PROG24` MoE (`gate` & `up` + `SwiGLU` / `SwiGLU-OAI`), supporting fused FWHT,
/// draft `plane_hi`-only mode, and GPU tile16 RDNA 3.5 WMMA.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_uprog24_ex(
    dev: &UmaDevice,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    act_scratch: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
    draft_hi_only: bool,
    fuse_fwht: bool,
) {
    moe_stage1_uprog24_with_tiles(
        dev,
        gate_hi,
        gate_lo,
        gate_sc,
        up_hi,
        up_lo,
        up_sc,
        x_rot,
        top_idx,
        tile_scratch,
        false,
        act_scratch,
        batch,
        h,
        d_ff,
        k_used,
        if use_oai { 1 } else { 0 },
        alpha,
        limit,
        draft_hi_only,
        fuse_fwht,
    );
}

/// Stage 1 for `U_PROG24` MoE with selectable activation (`0`=SwiGLU, `1`=SwiGLU-OAI, `2`=SiTU),
/// supporting fused FWHT, draft `plane_hi`-only mode, and GPU tile16 RDNA 3.5 WMMA.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_uprog24_act(
    dev: &UmaDevice,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    act_scratch: &GpuBuffer,
    act_rot_scratch: Option<&GpuBuffer>,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    p0: f32,
    p1: f32,
    act_kind: u32,
    draft_hi_only: bool,
) {
    let want_fwht = act_rot_scratch.is_some();
    let fused = if let Some(rot) = act_rot_scratch {
        let can_wmma = !draft_hi_only
            && batch >= moe_wmma_min_batch()
            && dev.supports_cmma_f16_f32
            && dev.profile.plane_dim == 32
            && batch * k_used <= 6144
            && h.is_multiple_of(128)
            && d_ff.is_multiple_of(64)
            && x_rot.len.is_multiple_of(4);
        let can_sparse = !draft_hi_only
            && batch >= 2
            && batch < moe_wmma_min_batch()
            && batch * k_used <= 6144
            && dev.profile.plane_dim == 32
            && dev.cube_dim_1d(256) >= 32
            && d_ff.is_multiple_of(32);
        let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
        let n_experts = gate_sc.len / gu_sc_stride.max(1);
        let can_tiled_vec2 = !draft_hi_only
            && !can_sparse
            && !can_wmma
            && !dev.supports_cmma_f16_f32
            && dev.plane_size_min >= 16
            && batch >= 8
            && batch * k_used <= 6144
            && (1..=MAX_EXPERTS_GPU).contains(&n_experts)
            && h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && x_rot.len.is_multiple_of(4)
            && gate_hi.len.is_multiple_of(2)
            && gate_lo.len.is_multiple_of(2)
            && up_hi.len.is_multiple_of(2)
            && up_lo.len.is_multiple_of(2);
        let can_w16 = !can_sparse
            && !can_wmma
            && !can_tiled_vec2
            && x_rot.len.is_multiple_of(4)
            && gate_hi.len.is_multiple_of(2)
            && gate_lo.len.is_multiple_of(2)
            && up_hi.len.is_multiple_of(2)
            && up_lo.len.is_multiple_of(2)
            && !dev.has_fixed_plane_dim(32)
            && dev.plane_size_min >= 16
            && dev.profile.plane_dim != 64
            && d_ff.is_multiple_of(32);
        let can_vec4 = !can_sparse
            && !can_wmma
            && !can_tiled_vec2
            && !can_w16
            && dev.has_fixed_plane_dim(32)
            && d_ff.is_multiple_of(32)
            && x_rot.len.is_multiple_of(4)
            && gate_hi.len.is_multiple_of(2)
            && gate_lo.len.is_multiple_of(2)
            && up_hi.len.is_multiple_of(2)
            && up_lo.len.is_multiple_of(2);
        let will_fuse = want_fwht && (can_wmma || can_sparse || can_w16 || can_vec4);
        moe_stage1_uprog24_with_tiles(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            x_rot,
            top_idx,
            tile_scratch,
            false,
            if will_fuse { rot } else { act_scratch },
            batch,
            h,
            d_ff,
            k_used,
            act_kind,
            p0,
            p1,
            draft_hi_only,
            will_fuse,
        );
        if !will_fuse {
            crate::uma_quant_kernels::fwht_rows_block32(
                dev,
                act_scratch,
                rot,
                batch * k_used * d_ff,
            );
        }
        return;
    } else {
        false
    };
    moe_stage1_uprog24_with_tiles(
        dev,
        gate_hi,
        gate_lo,
        gate_sc,
        up_hi,
        up_lo,
        up_sc,
        x_rot,
        top_idx,
        tile_scratch,
        false,
        act_scratch,
        batch,
        h,
        d_ff,
        k_used,
        act_kind,
        p0,
        p1,
        draft_hi_only,
        fused,
    );
}

#[allow(clippy::too_many_arguments)]
fn moe_stage1_uprog24_with_tiles(
    dev: &UmaDevice,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    tiles_prebuilt: bool,
    act_scratch: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    act_kind: u32,
    alpha: f32,
    limit: f32,
    draft_hi_only: bool,
    fuse_fwht: bool,
) {
    assert!(
        h.is_multiple_of(32) && d_ff.is_multiple_of(32),
        "moe_stage1_uprog24 requires h % 32 == 0 and d_ff % 32 == 0"
    );
    let pdim = dev.profile.plane_dim.max(32);
    let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 32) * 2;
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let n_slots = batch * k_used;
    let wmma_min = moe_wmma_min_batch();
    if !draft_hi_only
        && batch >= 2
        && batch < wmma_min
        && n_slots <= 6144
        && dev.profile.plane_dim == 32
        && dev.cube_dim_1d(256) >= 32
    {
        let max_tiles = (n_slots / 16 + 512).min(n_slots).max(1);
        let needed_meta = max_tiles * 34;
        let owned_tm;
        let owned_tc;
        let (tm_buf, tc_buf, build_now) = match tile_scratch {
            Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc, !tiles_prebuilt),
            _ => {
                owned_tm = dev.empty_u32(needed_meta);
                owned_tc = dev.empty_u32(1);
                (&owned_tm, &owned_tc, true)
            }
        };
        if build_now {
            moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);
        }
        let do_fuse = fuse_fwht && d_ff.is_multiple_of(32);
        let cube_dim = if do_fuse { 256 } else { dev.cube_dim_1d(256) };
        let planes_per_cube = (cube_dim / pdim).max(1);
        let cubes_x = if do_fuse {
            d_ff.div_ceil(32) as u32
        } else {
            (d_ff.div_ceil(4) as u32).div_ceil(planes_per_cube).max(1)
        };
        unsafe {
            moe_gate_up_uprog24_sparse_tile16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, max_tiles as u32, 1),
                CubeDim::new_1d(cube_dim),
                gate_hi.as_arg(),
                gate_lo.as_arg(),
                gate_sc.as_arg(),
                up_hi.as_arg(),
                up_lo.as_arg(),
                up_sc.as_arg(),
                x_rot.as_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                act_scratch.as_arg(),
                d_ff as u32,
                h as u32,
                k_used as u32,
                gu_bp_stride as u32,
                gu_sc_stride as u32,
                alpha,
                limit,
                act_kind,
                do_fuse,
            );
        }
        dev.record_launch();
        return;
    }
    if !draft_hi_only
        && batch >= wmma_min
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && n_slots <= 6144
        && h.is_multiple_of(128)
        && d_ff.is_multiple_of(64)
        && x_rot.len.is_multiple_of(4)
    {
        let max_tiles = (n_slots / 16 + 512).min(n_slots).max(1);
        let needed_meta = max_tiles * 34;
        let owned_tm;
        let owned_tc;
        let (tm_buf, tc_buf, build_now) = match tile_scratch {
            Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc, !tiles_prebuilt),
            _ => {
                owned_tm = dev.empty_u32(needed_meta);
                owned_tc = dev.empty_u32(1);
                (&owned_tm, &owned_tc, true)
            }
        };
        if build_now {
            moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);
        }
        unsafe {
            moe_gate_up_uprog24_wmma_tile16_k128_w256_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(d_ff.div_ceil(64) as u32, max_tiles as u32, 1),
                CubeDim::new_1d(256),
                gate_hi.as_arg(),
                gate_lo.as_arg(),
                gate_sc.as_arg(),
                up_hi.as_arg(),
                up_lo.as_arg(),
                up_sc.as_arg(),
                x_rot.as_vec4_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                act_scratch.as_arg(),
                d_ff as u32,
                h as u32,
                k_used as u32,
                gu_bp_stride as u32,
                gu_sc_stride as u32,
                alpha,
                limit,
                act_kind,
                fuse_fwht,
            );
        }
        dev.record_launch();
        return;
    }
    let n_experts = gate_sc.len / gu_sc_stride.max(1);
    if !draft_hi_only
        && !fuse_fwht
        && !dev.supports_cmma_f16_f32
        && dev.plane_size_min >= 16
        && batch >= 8
        && n_slots <= 6144
        && (1..=MAX_EXPERTS_GPU).contains(&n_experts)
        && h.is_multiple_of(32)
        && d_ff.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
        && gate_hi.len.is_multiple_of(2)
        && gate_lo.len.is_multiple_of(2)
        && up_hi.len.is_multiple_of(2)
        && up_lo.len.is_multiple_of(2)
    {
        let max_tiles = (n_slots / 16 + n_experts).min(n_slots).max(1);
        let needed_meta = max_tiles * 34;
        let owned_tm;
        let owned_tc;
        let (tm_buf, tc_buf) = match tile_scratch {
            Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc),
            _ => {
                owned_tm = dev.empty_u32(needed_meta);
                owned_tc = dev.empty_u32(1);
                (&owned_tm, &owned_tc)
            }
        };
        unsafe {
            moe_build_tiles16_any_gpu_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(256),
                top_idx.as_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                n_slots as u32,
                k_used as u32,
                n_experts as u32,
            );
            moe_gate_up_swiglu_uprog24_tiled_vec2_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(d_ff.div_ceil(16) as u32, max_tiles as u32, 1),
                CubeDim::new_1d(128),
                gate_hi.as_vec2_arg(),
                gate_lo.as_vec2_arg(),
                gate_sc.as_arg(),
                up_hi.as_vec2_arg(),
                up_lo.as_vec2_arg(),
                up_sc.as_arg(),
                x_rot.as_vec4_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                act_scratch.as_arg(),
                d_ff as u32,
                h as u32,
                k_used as u32,
                (gu_bp_stride / 2) as u32,
                gu_sc_stride as u32,
                alpha,
                limit,
                act_kind,
            );
        }
        dev.record_launch();
        dev.record_launch();
        return;
    }
    if x_rot.len.is_multiple_of(4)
        && gate_hi.len.is_multiple_of(2)
        && gate_lo.len.is_multiple_of(2)
        && up_hi.len.is_multiple_of(2)
        && up_lo.len.is_multiple_of(2)
        && !dev.has_fixed_plane_dim(32)
        && dev.plane_size_min >= 16
        && dev.profile.plane_dim != 64
        && (!fuse_fwht || d_ff.is_multiple_of(32))
    {
        let cubes_x = d_ff.div_ceil(32) as u32;
        unsafe {
            moe_gate_up_swiglu_uprog24_w16_vec2_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, k_used as u32, batch as u32),
                CubeDim::new_1d(128),
                gate_hi.as_vec2_arg(),
                gate_lo.as_vec2_arg(),
                gate_sc.as_arg(),
                up_hi.as_vec2_arg(),
                up_lo.as_vec2_arg(),
                up_sc.as_arg(),
                x_rot.as_vec4_arg(),
                top_idx.as_arg(),
                act_scratch.as_arg(),
                d_ff as u32,
                h as u32,
                k_used as u32,
                (gu_bp_stride / 2) as u32,
                gu_sc_stride as u32,
                alpha,
                limit,
                act_kind,
                draft_hi_only,
                fuse_fwht,
            );
        }
        dev.record_launch();
        return;
    }
    if x_rot.len.is_multiple_of(4)
        && gate_hi.len.is_multiple_of(2)
        && gate_lo.len.is_multiple_of(2)
        && up_hi.len.is_multiple_of(2)
        && up_lo.len.is_multiple_of(2)
        && dev.cube_dim_1d(256) >= pdim
    {
        let do_fuse = fuse_fwht && dev.has_fixed_plane_dim(32) && d_ff.is_multiple_of(32);
        let cube_dim = if do_fuse { 256 } else { dev.cube_dim_1d(256) };
        let planes_per_cube = (cube_dim / pdim).max(1);
        let rq_count = d_ff.div_ceil(4) as u32;
        let cubes_x = if do_fuse {
            d_ff.div_ceil(32) as u32
        } else {
            rq_count.div_ceil(planes_per_cube).max(1)
        };
        unsafe {
            moe_gate_up_swiglu_uprog24_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, k_used as u32, batch as u32),
                CubeDim::new_1d(cube_dim),
                gate_hi.as_vec2_arg(),
                gate_lo.as_vec2_arg(),
                gate_sc.as_arg(),
                up_hi.as_vec2_arg(),
                up_lo.as_vec2_arg(),
                up_sc.as_arg(),
                x_rot.as_vec4_arg(),
                top_idx.as_arg(),
                act_scratch.as_arg(),
                d_ff as u32,
                h as u32,
                k_used as u32,
                (gu_bp_stride / 2) as u32,
                gu_sc_stride as u32,
                alpha,
                limit,
                act_kind,
                draft_hi_only,
                do_fuse,
            );
        }
        dev.record_launch();
        return;
    }
    unsafe {
        moe_gate_up_swiglu_uprog24_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(4) as u32, k_used as u32, batch as u32),
            CubeDim::new_1d(pdim),
            gate_hi.as_arg(),
            gate_lo.as_arg(),
            gate_sc.as_arg(),
            up_hi.as_arg(),
            up_lo.as_arg(),
            up_sc.as_arg(),
            x_rot.as_arg(),
            top_idx.as_arg(),
            act_scratch.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            gu_bp_stride as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            act_kind,
        );
    }
    dev.record_launch();
}

/// Stage 1 for `U_PROG24` MoE (`gate` & `up` + `SwiGLU` / `SwiGLU-OAI`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_uprog24(
    dev: &UmaDevice,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_scratch: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
) {
    moe_stage1_uprog24_ex(
        dev,
        gate_hi,
        gate_lo,
        gate_sc,
        up_hi,
        up_lo,
        up_sc,
        x_rot,
        top_idx,
        None,
        act_scratch,
        batch,
        h,
        d_ff,
        k_used,
        use_oai,
        alpha,
        limit,
        false,
        false,
    );
}

/// Stage 2 for `U_PROG24` MoE supporting draft `plane_hi`-only mode and GPU tile16 RDNA 3.5 WMMA.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_uprog24_ex(
    dev: &UmaDevice,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    draft_hi_only: bool,
) {
    moe_stage2_uprog24_with_tiles(
        dev,
        down_hi,
        down_lo,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        slot_scratch,
        tile_scratch,
        false,
        out,
        batch,
        h,
        d_ff,
        k_used,
        draft_hi_only,
    );
}

#[allow(clippy::too_many_arguments)]
fn moe_stage2_uprog24_with_tiles(
    dev: &UmaDevice,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    tiles_prebuilt: bool,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    draft_hi_only: bool,
) {
    assert!(
        h.is_multiple_of(32) && d_ff.is_multiple_of(32),
        "moe_stage2_uprog24 requires h % 32 == 0 and d_ff % 32 == 0"
    );
    let pdim = dev.profile.plane_dim.max(32);
    let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 32) * 2;
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let n_slots = batch * k_used;
    let wmma_min = moe_wmma_min_batch();
    if !draft_hi_only
        && batch >= 2
        && batch < wmma_min
        && n_slots <= 6144
        && dev.profile.plane_dim == 32
        && dev.cube_dim_1d(256) >= 32
    {
        let needed_slots = n_slots * h;
        let owned_slot_out;
        let slot_out = match slot_scratch {
            Some(s) if s.len >= needed_slots => s,
            _ => {
                owned_slot_out = dev.empty_f32(needed_slots);
                &owned_slot_out
            }
        };
        let max_tiles = (n_slots / 16 + 512).min(n_slots).max(1);
        let needed_meta = max_tiles * 34;
        let owned_tm;
        let owned_tc;
        let (tm_buf, tc_buf, build_now) = match tile_scratch {
            Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc, !tiles_prebuilt),
            _ => {
                owned_tm = dev.empty_u32(needed_meta);
                owned_tc = dev.empty_u32(1);
                (&owned_tm, &owned_tc, true)
            }
        };
        if build_now {
            moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);
        }
        let cube_dim = dev.cube_dim_1d(256);
        let planes_per_cube = (cube_dim / pdim).max(1);
        let cubes_x = (h.div_ceil(4) as u32).div_ceil(planes_per_cube).max(1);
        unsafe {
            moe_down_uprog24_sparse_tile16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, max_tiles as u32, 1),
                CubeDim::new_1d(cube_dim),
                down_hi.as_arg(),
                down_lo.as_arg(),
                down_sc.as_arg(),
                act_rot_scratch.as_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                slot_out.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                dn_bp_stride as u32,
                dn_sc_stride as u32,
            );
        }
        dev.record_launch();
        launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
        );
        return;
    }
    if !draft_hi_only
        && batch >= wmma_min
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && n_slots <= 6144
        && d_ff.is_multiple_of(128)
        && h.is_multiple_of(64)
        && act_rot_scratch.len.is_multiple_of(4)
    {
        let needed_slots = batch * k_used * h;
        let owned_slot_out;
        let slot_out = match slot_scratch {
            Some(s) if s.len >= needed_slots => s,
            _ => {
                owned_slot_out = dev.empty_f32(needed_slots);
                &owned_slot_out
            }
        };
        let max_tiles = (n_slots / 16 + 512).min(n_slots).max(1);
        let needed_meta = max_tiles * 34;
        let owned_tm;
        let owned_tc;
        let (tm_buf, tc_buf, build_now) = match tile_scratch {
            Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc, !tiles_prebuilt),
            _ => {
                owned_tm = dev.empty_u32(needed_meta);
                owned_tc = dev.empty_u32(1);
                (&owned_tm, &owned_tc, true)
            }
        };
        if build_now {
            moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);
        }
        unsafe {
            moe_down_uprog24_wmma_tile16_k128_w256_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h.div_ceil(64) as u32, max_tiles as u32, 1),
                CubeDim::new_1d(256),
                down_hi.as_arg(),
                down_lo.as_arg(),
                down_sc.as_arg(),
                act_rot_scratch.as_vec4_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                slot_out.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                dn_bp_stride as u32,
                dn_sc_stride as u32,
            );
        }
        dev.record_launch();
        launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
        );
        return;
    }
    let n_experts = down_sc.len / dn_sc_stride.max(1);
    if !draft_hi_only
        && !dev.supports_cmma_f16_f32
        && dev.plane_size_min >= 16
        && batch >= 8
        && n_slots <= 6144
        && (1..=MAX_EXPERTS_GPU).contains(&n_experts)
        && h.is_multiple_of(32)
        && d_ff.is_multiple_of(32)
        && act_rot_scratch.len.is_multiple_of(4)
        && down_hi.len.is_multiple_of(2)
        && down_lo.len.is_multiple_of(2)
    {
        let needed_slots = batch * k_used * h;
        let owned_slot_out;
        let slot_out = match slot_scratch {
            Some(s) if s.len >= needed_slots => s,
            _ => {
                owned_slot_out = dev.empty_f32(needed_slots);
                &owned_slot_out
            }
        };
        let max_tiles = (n_slots / 16 + n_experts).min(n_slots).max(1);
        let needed_meta = max_tiles * 34;
        let owned_tm;
        let owned_tc;
        let (tm_buf, tc_buf) = match tile_scratch {
            Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc),
            _ => {
                owned_tm = dev.empty_u32(needed_meta);
                owned_tc = dev.empty_u32(1);
                (&owned_tm, &owned_tc)
            }
        };
        let has_pre_tiles =
            tile_scratch.is_some_and(|(tm, tc)| tm.len >= needed_meta && tc.len >= 1);
        unsafe {
            if !tiles_prebuilt || !has_pre_tiles {
                moe_build_tiles16_any_gpu_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(256),
                    top_idx.as_arg(),
                    tm_buf.as_arg(),
                    tc_buf.as_arg(),
                    n_slots as u32,
                    k_used as u32,
                    n_experts as u32,
                );
            }
            moe_down_uprog24_tiled_vec2_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h.div_ceil(16) as u32, max_tiles as u32, 1),
                CubeDim::new_1d(128),
                down_hi.as_vec2_arg(),
                down_lo.as_vec2_arg(),
                down_sc.as_arg(),
                act_rot_scratch.as_vec4_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                slot_out.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                (dn_bp_stride / 2) as u32,
                dn_sc_stride as u32,
            );
        }
        if !tiles_prebuilt || !has_pre_tiles {
            dev.record_launch();
        }
        dev.record_launch();
        launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
        );
        return;
    }
    if act_rot_scratch.len.is_multiple_of(4)
        && down_hi.len.is_multiple_of(2)
        && down_lo.len.is_multiple_of(2)
        && dev.cube_dim_1d(256) >= pdim
    {
        let cube_dim = dev.cube_dim_1d(256);
        let planes_per_cube = (cube_dim / pdim).max(1);
        let rq_count = h.div_ceil(4) as u32;
        let cubes_x = rq_count.div_ceil(planes_per_cube).max(1);
        unsafe {
            moe_down_weighted_uprog24_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, batch as u32, 1),
                CubeDim::new_1d(cube_dim),
                down_hi.as_vec2_arg(),
                down_lo.as_vec2_arg(),
                down_sc.as_arg(),
                act_rot_scratch.as_vec4_arg(),
                top_idx.as_arg(),
                top_w.as_arg(),
                sh_buf.as_arg(),
                out.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                (dn_bp_stride / 2) as u32,
                dn_sc_stride as u32,
                has_shared,
                draft_hi_only,
            );
        }
        dev.record_launch();
        return;
    }
    unsafe {
        moe_down_weighted_uprog24_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(4) as u32, batch as u32, 1),
            CubeDim::new_1d(pdim),
            down_hi.as_arg(),
            down_lo.as_arg(),
            down_sc.as_arg(),
            act_rot_scratch.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_bp_stride as u32,
            dn_sc_stride as u32,
            has_shared,
        );
    }
    dev.record_launch();
}

/// Stage 2 for `U_PROG24` MoE: weighted `down` accumulation from FWHT-rotated `act_rot_scratch`.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_uprog24(
    dev: &UmaDevice,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    moe_stage2_uprog24_ex(
        dev,
        down_hi,
        down_lo,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        None,
        None,
        out,
        batch,
        h,
        d_ff,
        k_used,
        false,
    );
}

/// Zero-drain `B=1` `U_PROG24` `dp4a` MoE forward consuming pre-FWHT `Q8_1` input `(x_q8_qs, x_q8_scales)`.
/// `act_q8_qs` (`>= k_used * d_ff / 4` u32s) and `act_q8_scales` (`>= k_used * d_ff / 32` f32s) must be distinct buffers.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24_q8_1(
    dev: &UmaDevice,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
) {
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && dev.plane_size_min >= 16
            && gate_hi.len.is_multiple_of(2)
            && gate_lo.len.is_multiple_of(2)
            && up_hi.len.is_multiple_of(2)
            && up_lo.len.is_multiple_of(2)
            && down_hi.len.is_multiple_of(2)
            && down_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && act_q8_qs.len.is_multiple_of(4),
        "moe_forward_uprog24_q8_1 requires h%32==0, d_ff%32==0, plane_size_min>=16, vec2 weights, vec4 q8_1"
    );
    let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 32) * 2;
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 32) * 2;
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let (has_shared_gate, sh_gate_buf) = match shared_gate {
        Some(g) => (true, g),
        None => (false, top_w),
    };
    unsafe {
        moe_gate_up_swiglu_uprog24_w16_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(32) as u32, k_used as u32, 1),
            CubeDim::new_1d(128),
            gate_hi.as_vec2_arg(),
            gate_lo.as_vec2_arg(),
            gate_sc.as_arg(),
            up_hi.as_vec2_arg(),
            up_lo.as_vec2_arg(),
            up_sc.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            top_idx.as_arg(),
            act_q8_qs.as_arg(),
            act_q8_scales.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            (gu_bp_stride / 2) as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            use_oai,
        );
        moe_down_weighted_uprog24_w16_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(8).max(1) as u32, 1, 1),
            CubeDim::new_1d(64),
            down_hi.as_vec2_arg(),
            down_lo.as_vec2_arg(),
            down_sc.as_arg(),
            act_q8_qs.as_vec4_arg(),
            act_q8_scales.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            sh_gate_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            (dn_bp_stride / 2) as u32,
            dn_sc_stride as u32,
            has_shared,
            has_shared_gate,
        );
    }
    dev.record_launch();
    dev.record_launch();
}

/// Self-draft `B=1` `2.25 bpw` (`plane_hi` only) `dp4a` MoE forward consuming pre-FWHT `Q8_1` input `(x_q8_qs, x_q8_scales)`.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24_draft_q8_1(
    dev: &UmaDevice,
    gate_hi: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
) {
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && dev.plane_size_min >= 16
            && gate_hi.len.is_multiple_of(2)
            && up_hi.len.is_multiple_of(2)
            && down_hi.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && act_q8_qs.len.is_multiple_of(4),
        "moe_forward_uprog24_draft_q8_1 requires h%32==0, d_ff%32==0, plane_size_min>=16, vec2 weights, vec4 q8_1"
    );
    let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 32) * 2;
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 32) * 2;
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let (has_shared_gate, sh_gate_buf) = match shared_gate {
        Some(g) => (true, g),
        None => (false, top_w),
    };
    unsafe {
        moe_gate_up_swiglu_uprog24_draft_w16_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(32) as u32, k_used as u32, 1),
            CubeDim::new_1d(128),
            gate_hi.as_vec2_arg(),
            gate_sc.as_arg(),
            up_hi.as_vec2_arg(),
            up_sc.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            top_idx.as_arg(),
            act_q8_qs.as_arg(),
            act_q8_scales.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            (gu_bp_stride / 2) as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            use_oai,
        );
        moe_down_weighted_uprog24_draft_w16_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(8).max(1) as u32, 1, 1),
            CubeDim::new_1d(64),
            down_hi.as_vec2_arg(),
            down_sc.as_arg(),
            act_q8_qs.as_vec4_arg(),
            act_q8_scales.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            sh_gate_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            (dn_bp_stride / 2) as u32,
            dn_sc_stride as u32,
            has_shared,
            has_shared_gate,
        );
    }
    dev.record_launch();
    dev.record_launch();
}

/// Expert-tiled `dp4a` `U_PROG24` MoE forward for prefill/verify (`batch >= 2`) consuming pre-FWHT `Q8_1` input.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24_q8_1_batch(
    dev: &UmaDevice,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
) {
    let n_slots = batch * k_used;
    let n_experts = gate_sc.len / (d_ff.div_ceil(4) * (h / 32)).max(1);
    assert!(
        batch >= 2
            && h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && dev.supports_native_dp4a
            && dev.supports_f16
            && dev.plane_size_min >= 16
            && n_slots <= 6144
            && (1..=MAX_EXPERTS_GPU).contains(&n_experts)
            && gate_hi.len.is_multiple_of(2)
            && gate_lo.len.is_multiple_of(2)
            && up_hi.len.is_multiple_of(2)
            && up_lo.len.is_multiple_of(2)
            && down_hi.len.is_multiple_of(2)
            && down_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && act_q8_qs.len.is_multiple_of(4),
        "moe_forward_uprog24_q8_1_batch requirements not met"
    );
    let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 32) * 2;
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 32) * 2;
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let needed_slots = n_slots * h;
    let owned_slot_out;
    let slot_out = match slot_scratch {
        Some(s) if s.len >= needed_slots => s,
        _ => {
            owned_slot_out = dev.empty_f32(needed_slots);
            &owned_slot_out
        }
    };
    let max_tiles = (n_slots / 16 + n_experts).min(n_slots).max(1);
    let needed_meta = max_tiles * 34;
    let owned_tm;
    let owned_tc;
    let (tm_buf, tc_buf) = match tile_scratch {
        Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc),
        _ => {
            owned_tm = dev.empty_u32(needed_meta);
            owned_tc = dev.empty_u32(1);
            (&owned_tm, &owned_tc)
        }
    };
    unsafe {
        moe_build_tiles16_any_gpu_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(256),
            top_idx.as_arg(),
            tm_buf.as_arg(),
            tc_buf.as_arg(),
            n_slots as u32,
            k_used as u32,
            n_experts as u32,
        );
        moe_gate_up_swiglu_uprog24_tiled_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static((d_ff / 32) as u32, max_tiles as u32, 1),
            CubeDim::new_1d(256),
            gate_hi.as_vec2_arg(),
            gate_lo.as_vec2_arg(),
            gate_sc.as_arg(),
            up_hi.as_vec2_arg(),
            up_lo.as_vec2_arg(),
            up_sc.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            tm_buf.as_arg(),
            tc_buf.as_arg(),
            act_q8_qs.as_arg(),
            act_q8_scales.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            (gu_bp_stride / 2) as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            use_oai,
        );
        moe_down_uprog24_tiled_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(16) as u32, max_tiles as u32, 1),
            CubeDim::new_1d(128),
            down_hi.as_vec2_arg(),
            down_lo.as_vec2_arg(),
            down_sc.as_arg(),
            act_q8_qs.as_vec4_arg(),
            act_q8_scales.as_arg(),
            tm_buf.as_arg(),
            tc_buf.as_arg(),
            slot_out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            (dn_bp_stride / 2) as u32,
            dn_sc_stride as u32,
        );
    }
    dev.record_launch();
    dev.record_launch();
    dev.record_launch();
    launch_moe_reduce_slots_with_shared(
        dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
    );
}

/// Zero-drain GPU MoE forward for `U_PROG24` (4.25 bpw) with fused FWHT, WMMA prefill, and optional `draft_hi_only`.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24_ex(
    dev: &UmaDevice,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_scratch: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
    draft_hi_only: bool,
) {
    if !draft_hi_only
        && batch == 1
        && dev.supports_native_dp4a
        && dev.supports_f16
        && dev.plane_size_min >= 16
        && h.is_multiple_of(32)
        && d_ff.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
        && gate_hi.len.is_multiple_of(2)
        && gate_lo.len.is_multiple_of(2)
        && up_hi.len.is_multiple_of(2)
        && up_lo.len.is_multiple_of(2)
        && down_hi.len.is_multiple_of(2)
        && down_lo.len.is_multiple_of(2)
        && act_scratch.len >= (k_used * d_ff / 4).next_multiple_of(4)
        && act_rot_scratch.len >= k_used * d_ff / 32
        && let (Some(s_slot), Some((tm, _))) = (slot_scratch, tile_scratch)
        && tm.len >= (h / 4).next_multiple_of(4)
        && s_slot.len >= h / 32
    {
        crate::gemv::quantize_f32_to_q8_1(dev, x_rot, tm, s_slot, 1, h);
        moe_forward_uprog24_q8_1(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            down_hi,
            down_lo,
            down_sc,
            tm,
            s_slot,
            top_idx,
            top_w,
            act_scratch,
            act_rot_scratch,
            shared_out,
            None,
            out,
            h,
            d_ff,
            k_used,
            use_oai,
            alpha,
            limit,
        );
        return;
    }
    let n_experts = gate_sc.len / (d_ff.div_ceil(4) * (h / 32)).max(1);
    let will_tile_stage1 = !draft_hi_only
        && ((!dev.supports_cmma_f16_f32
            && dev.plane_size_min >= 16
            && batch >= 8
            && batch * k_used <= 6144
            && (1..=MAX_EXPERTS_GPU).contains(&n_experts)
            && h.is_multiple_of(32)
            && d_ff.is_multiple_of(32))
            || (dev.supports_cmma_f16_f32
                && dev.profile.plane_dim == 32
                && batch >= moe_wmma_min_batch()
                && batch * k_used <= 6144
                && h.is_multiple_of(128)
                && d_ff.is_multiple_of(64)));
    let can_fuse = !will_tile_stage1
        && (dev.has_fixed_plane_dim(32)
            || (dev.plane_size_min >= 16 && dev.profile.plane_dim != 64))
        && d_ff.is_multiple_of(32)
        && act_rot_scratch.len.is_multiple_of(4)
        && dev.cube_dim_1d(256) >= 32;
    let s1_dst = if can_fuse {
        act_rot_scratch
    } else {
        act_scratch
    };
    let n_slots = batch * k_used;
    let mut owned_tm_opt: Option<GpuBuffer> = None;
    let mut owned_tc_opt: Option<GpuBuffer> = None;
    let prebuilt = if !draft_hi_only && batch >= 2 && n_slots <= 6144 && dev.profile.plane_dim == 32
    {
        let max_tiles = (n_slots / 16 + 512).min(n_slots).max(1);
        let needed_meta = max_tiles * 34;
        let use_scratch =
            matches!(tile_scratch, Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1);
        if !use_scratch {
            owned_tm_opt = Some(dev.empty_u32(needed_meta));
            owned_tc_opt = Some(dev.empty_u32(1));
        }
        let (tm_buf, tc_buf) = match (&owned_tm_opt, &owned_tc_opt) {
            (Some(tm), Some(tc)) => (tm, tc),
            _ => tile_scratch.unwrap(),
        };
        moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);
        true
    } else {
        false
    };
    let shared_tiles = match (&owned_tm_opt, &owned_tc_opt) {
        (Some(tm), Some(tc)) => Some((tm, tc)),
        _ => tile_scratch,
    };
    moe_stage1_uprog24_with_tiles(
        dev,
        gate_hi,
        gate_lo,
        gate_sc,
        up_hi,
        up_lo,
        up_sc,
        x_rot,
        top_idx,
        shared_tiles,
        prebuilt,
        s1_dst,
        batch,
        h,
        d_ff,
        k_used,
        if use_oai { 1 } else { 0 },
        alpha,
        limit,
        draft_hi_only,
        can_fuse,
    );
    if !can_fuse {
        crate::uma_quant_kernels::fwht_rows_block32(
            dev,
            act_scratch,
            act_rot_scratch,
            batch * k_used * d_ff,
        );
    }
    moe_stage2_uprog24_with_tiles(
        dev,
        down_hi,
        down_lo,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        slot_scratch,
        shared_tiles,
        prebuilt,
        out,
        batch,
        h,
        d_ff,
        k_used,
        draft_hi_only,
    );
}

/// Zero-drain GPU MoE forward for `U_PROG24` (4.25 bpw) 3D packed experts.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24(
    dev: &UmaDevice,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_scratch: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
) {
    moe_forward_uprog24_ex(
        dev,
        gate_hi,
        gate_lo,
        gate_sc,
        up_hi,
        up_lo,
        up_sc,
        down_hi,
        down_lo,
        down_sc,
        x_rot,
        top_idx,
        top_w,
        act_scratch,
        act_rot_scratch,
        shared_out,
        None,
        None,
        out,
        batch,
        h,
        d_ff,
        k_used,
        use_oai,
        alpha,
        limit,
        false,
    );
}

/// Self-speculative `2.25 bpw` `plane_hi`-only MoE forward for `U_PROG24` (`2x` lower MoE bandwidth).
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24_draft(
    dev: &UmaDevice,
    gate_hi: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_scratch: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
) {
    moe_forward_uprog24_ex(
        dev,
        gate_hi,
        gate_hi,
        gate_sc,
        up_hi,
        up_hi,
        up_sc,
        down_hi,
        down_hi,
        down_sc,
        x_rot,
        top_idx,
        top_w,
        act_scratch,
        act_rot_scratch,
        shared_out,
        None,
        None,
        out,
        batch,
        h,
        d_ff,
        k_used,
        use_oai,
        alpha,
        limit,
        true,
    );
}

/// Zero-drain mixed MoE forward (`U3_TMAC_64` gate/up -> fused FWHT -> `U_PROG24` down) for `m31-1m-hq`.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_u3_tmac_64_uprog24_down(
    dev: &UmaDevice,
    gate_bp: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_bp: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_scratch: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
    draft_hi_only: bool,
) {
    let can_fuse = dev.profile.plane_dim == 32 && d_ff.is_multiple_of(32);
    let s1_dst = if can_fuse {
        act_rot_scratch
    } else {
        act_scratch
    };
    moe_stage1_u3_tmac_64_ex(
        dev,
        gate_bp,
        gate_sc,
        up_bp,
        up_sc,
        x_rot,
        top_idx,
        tile_scratch,
        s1_dst,
        batch,
        h,
        d_ff,
        k_used,
        use_oai,
        alpha,
        limit,
        can_fuse,
    );
    if !can_fuse {
        crate::uma_quant_kernels::fwht_rows_block32(
            dev,
            act_scratch,
            act_rot_scratch,
            batch * k_used * d_ff,
        );
    }
    moe_stage2_uprog24_ex(
        dev,
        down_hi,
        down_lo,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        slot_scratch,
        tile_scratch,
        out,
        batch,
        h,
        d_ff,
        k_used,
        draft_hi_only,
    );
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
    dev: &UmaDevice,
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

/// Fused Stage 1 for `U2_TMAC` MoE (`[bp_sign, bp_mag]` per 32 FWHT weights + UE5M3 scale).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_gate_up_swiglu_oai_u2_tmac_kernel(
    gate_bp: &[u32],
    gate_sc: &[u32],
    up_bp: &[u32],
    up_sc: &[u32],
    x_rot: &[f32],
    top_idx: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
) {
    let rq = CUBE_POS_X as usize;
    let slot = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 32usize;
    let row0 = rq * 4usize;

    let exp_id = top_idx[t * ku + slot] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);
    let x_base = t * h_u;

    let r0_off = row0 * bpr * 2usize;
    let r1_off = (row0 + 1usize) * bpr * 2usize;
    let r2_off = (row0 + 2usize) * bpr * 2usize;
    let r3_off = (row0 + 3usize) * bpr * 2usize;

    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut g2 = 0.0f32;
    let mut g3 = 0.0f32;
    let mut u0 = 0.0f32;
    let mut u1 = 0.0f32;
    let mut u2 = 0.0f32;
    let mut u3 = 0.0f32;

    let mut b_idx = lane;
    while b_idx < bpr {
        let g_sp = gate_sc[sc_base + rq * bpr + b_idx];
        let u_sp = up_sc[sc_base + rq * bpr + b_idx];
        let gs0 = unpack_ue5m3(g_sp);
        let gs1 = unpack_ue5m3(g_sp >> 8u32);
        let gs2 = unpack_ue5m3(g_sp >> 16u32);
        let gs3 = unpack_ue5m3(g_sp >> 24u32);
        let us0 = unpack_ue5m3(u_sp);
        let us1 = unpack_ue5m3(u_sp >> 8u32);
        let us2 = unpack_ue5m3(u_sp >> 16u32);
        let us3 = unpack_ue5m3(u_sp >> 24u32);

        let bp_off = b_idx * 2usize;
        let gsg0 = gate_bp[bp_base + r0_off + bp_off];
        let gmg0 = gate_bp[bp_base + r0_off + bp_off + 1usize];
        let gsg1 = gate_bp[bp_base + r1_off + bp_off];
        let gmg1 = gate_bp[bp_base + r1_off + bp_off + 1usize];
        let gsg2 = gate_bp[bp_base + r2_off + bp_off];
        let gmg2 = gate_bp[bp_base + r2_off + bp_off + 1usize];
        let gsg3 = gate_bp[bp_base + r3_off + bp_off];
        let gmg3 = gate_bp[bp_base + r3_off + bp_off + 1usize];

        let usg0 = up_bp[bp_base + r0_off + bp_off];
        let umg0 = up_bp[bp_base + r0_off + bp_off + 1usize];
        let usg1 = up_bp[bp_base + r1_off + bp_off];
        let umg1 = up_bp[bp_base + r1_off + bp_off + 1usize];
        let usg2 = up_bp[bp_base + r2_off + bp_off];
        let umg2 = up_bp[bp_base + r2_off + bp_off + 1usize];
        let usg3 = up_bp[bp_base + r3_off + bp_off];
        let umg3 = up_bp[bp_base + r3_off + bp_off + 1usize];

        let mut dg0 = 0.0f32;
        let mut dg1 = 0.0f32;
        let mut dg2 = 0.0f32;
        let mut dg3 = 0.0f32;
        let mut du0 = 0.0f32;
        let mut du1 = 0.0f32;
        let mut du2 = 0.0f32;
        let mut du3 = 0.0f32;

        for i in 0..32usize {
            let sh = i as u32;
            let xv = x_rot[x_base + b_idx * 32usize + i];
            let gm0 = select(((gmg0 >> sh) & 1u32) != 0u32, 1.5104f32, 0.4528f32);
            let gm1 = select(((gmg1 >> sh) & 1u32) != 0u32, 1.5104f32, 0.4528f32);
            let gm2 = select(((gmg2 >> sh) & 1u32) != 0u32, 1.5104f32, 0.4528f32);
            let gm3 = select(((gmg3 >> sh) & 1u32) != 0u32, 1.5104f32, 0.4528f32);
            dg0 += select(((gsg0 >> sh) & 1u32) != 0u32, -gm0, gm0) * xv;
            dg1 += select(((gsg1 >> sh) & 1u32) != 0u32, -gm1, gm1) * xv;
            dg2 += select(((gsg2 >> sh) & 1u32) != 0u32, -gm2, gm2) * xv;
            dg3 += select(((gsg3 >> sh) & 1u32) != 0u32, -gm3, gm3) * xv;

            let um0 = select(((umg0 >> sh) & 1u32) != 0u32, 1.5104f32, 0.4528f32);
            let um1 = select(((umg1 >> sh) & 1u32) != 0u32, 1.5104f32, 0.4528f32);
            let um2 = select(((umg2 >> sh) & 1u32) != 0u32, 1.5104f32, 0.4528f32);
            let um3 = select(((umg3 >> sh) & 1u32) != 0u32, 1.5104f32, 0.4528f32);
            du0 += select(((usg0 >> sh) & 1u32) != 0u32, -um0, um0) * xv;
            du1 += select(((usg1 >> sh) & 1u32) != 0u32, -um1, um1) * xv;
            du2 += select(((usg2 >> sh) & 1u32) != 0u32, -um2, um2) * xv;
            du3 += select(((usg3 >> sh) & 1u32) != 0u32, -um3, um3) * xv;
        }
        g0 += gs0 * dg0;
        g1 += gs1 * dg1;
        g2 += gs2 * dg2;
        g3 += gs3 * dg3;
        u0 += us0 * du0;
        u1 += us1 * du1;
        u2 += us2 * du2;
        u3 += us3 * du3;
        b_idx += stride;
    }

    let sg0 = plane_sum(g0);
    let sg1 = plane_sum(g1);
    let sg2 = plane_sum(g2);
    let sg3 = plane_sum(g3);
    let su0 = plane_sum(u0);
    let su1 = plane_sum(u1);
    let su2 = plane_sum(u2);
    let su3 = plane_sum(u3);
    if UNIT_POS_PLANE == 0u32 {
        let out_base = (t * ku + slot) * dff_u + row0;
        if row0 < dff_u {
            act_out[out_base] = moe_act_val(sg0, su0, alpha, limit, act_kind);
        }
        if row0 + 1usize < dff_u {
            act_out[out_base + 1usize] = moe_act_val(sg1, su1, alpha, limit, act_kind);
        }
        if row0 + 2usize < dff_u {
            act_out[out_base + 2usize] = moe_act_val(sg2, su2, alpha, limit, act_kind);
        }
        if row0 + 3usize < dff_u {
            act_out[out_base + 3usize] = moe_act_val(sg3, su3, alpha, limit, act_kind);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_down_weighted_u2_tmac_kernel(
    down_bp: &[u32],
    down_sc: &[u32],
    act_rot: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
    #[comptime] has_shared: bool,
) {
    let rq = CUBE_POS_X as usize;
    let t = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 32usize;
    let row0 = rq * 4usize;

    let r0_off = row0 * bpr * 2usize;
    let r1_off = (row0 + 1usize) * bpr * 2usize;
    let r2_off = (row0 + 2usize) * bpr * 2usize;
    let r3_off = (row0 + 3usize) * bpr * 2usize;

    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;
    let mut total2 = 0.0f32;
    let mut total3 = 0.0f32;

    for slot in 0..ku {
        let w_exp = top_w[t * ku + slot];
        if w_exp > 0.0f32 {
            let exp_id = top_idx[t * ku + slot] as usize;
            let bp_base = exp_id * (bp_exp_stride as usize);
            let sc_base = exp_id * (sc_exp_stride as usize);
            let a_base = (t * ku + slot) * dff_u;

            let mut e0 = 0.0f32;
            let mut e1 = 0.0f32;
            let mut e2 = 0.0f32;
            let mut e3 = 0.0f32;

            let mut b_idx = lane;
            while b_idx < bpr {
                let sp = down_sc[sc_base + rq * bpr + b_idx];
                let s0 = unpack_ue5m3(sp);
                let s1 = unpack_ue5m3(sp >> 8u32);
                let s2 = unpack_ue5m3(sp >> 16u32);
                let s3 = unpack_ue5m3(sp >> 24u32);

                let bp_off = b_idx * 2usize;
                let sg0 = down_bp[bp_base + r0_off + bp_off];
                let mg0 = down_bp[bp_base + r0_off + bp_off + 1usize];
                let sg1 = down_bp[bp_base + r1_off + bp_off];
                let mg1 = down_bp[bp_base + r1_off + bp_off + 1usize];
                let sg2 = down_bp[bp_base + r2_off + bp_off];
                let mg2 = down_bp[bp_base + r2_off + bp_off + 1usize];
                let sg3 = down_bp[bp_base + r3_off + bp_off];
                let mg3 = down_bp[bp_base + r3_off + bp_off + 1usize];

                let mut d0 = 0.0f32;
                let mut d1 = 0.0f32;
                let mut d2 = 0.0f32;
                let mut d3 = 0.0f32;
                for i in 0..32usize {
                    let sh = i as u32;
                    let xv = act_rot[a_base + b_idx * 32usize + i];
                    let m0 = select(((mg0 >> sh) & 1u32) != 0u32, 1.5104f32, 0.4528f32);
                    let m1 = select(((mg1 >> sh) & 1u32) != 0u32, 1.5104f32, 0.4528f32);
                    let m2 = select(((mg2 >> sh) & 1u32) != 0u32, 1.5104f32, 0.4528f32);
                    let m3 = select(((mg3 >> sh) & 1u32) != 0u32, 1.5104f32, 0.4528f32);
                    d0 += select(((sg0 >> sh) & 1u32) != 0u32, -m0, m0) * xv;
                    d1 += select(((sg1 >> sh) & 1u32) != 0u32, -m1, m1) * xv;
                    d2 += select(((sg2 >> sh) & 1u32) != 0u32, -m2, m2) * xv;
                    d3 += select(((sg3 >> sh) & 1u32) != 0u32, -m3, m3) * xv;
                }
                e0 += s0 * d0;
                e1 += s1 * d1;
                e2 += s2 * d2;
                e3 += s3 * d3;
                b_idx += stride;
            }
            total0 += w_exp * e0;
            total1 += w_exp * e1;
            total2 += w_exp * e2;
            total3 += w_exp * e3;
        }
    }

    let r0 = plane_sum(total0);
    let r1 = plane_sum(total1);
    let r2 = plane_sum(total2);
    let r3 = plane_sum(total3);
    if UNIT_POS_PLANE == 0u32 {
        let out_off = t * h_u + row0;
        if row0 < h_u {
            out[out_off] = if has_shared {
                r0 + shared_out[out_off]
            } else {
                r0
            };
        }
        if row0 + 1usize < h_u {
            out[out_off + 1usize] = if has_shared {
                r1 + shared_out[out_off + 1usize]
            } else {
                r1
            };
        }
        if row0 + 2usize < h_u {
            out[out_off + 2usize] = if has_shared {
                r2 + shared_out[out_off + 2usize]
            } else {
                r2
            };
        }
        if row0 + 3usize < h_u {
            out[out_off + 3usize] = if has_shared {
                r3 + shared_out[out_off + 3usize]
            } else {
                r3
            };
        }
    }
}

/// 16-wave/CU (`29,568 B` LDS -> 2 WGs/CU) `M16 x N64 x K128` Split-K2 hardware WMMA Stage 1 for
/// `U2_TMAC` MoE: 4 waves tile `N=64` x 2 waves split `K=128`, optional fused FWHT-32 and SiTU/SwiGLU-OAI.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_gate_up_swiglu_oai_u2_tmac_wmma_tile16_k128_w256_kernel(
    gate_bp: &[u32],
    gate_sc: &[u32],
    up_bp: &[u32],
    up_sc: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    tile_count: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] fuse_fwht: bool,
    #[comptime] act_kind: u32,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let k_grp = p / 4usize;
    let wn = p % 4usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;

    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 32usize;
    let vec4_k = h_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 132usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 132usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 256usize);
    let mut sh_sgn_lut = Shared::<[Vector<f16, Const<4>>]>::new_slice(16usize);
    let mut sh_mag_lut = Shared::<[Vector<f16, Const<4>>]>::new_slice(16usize);

    if tid < 16usize {
        let pos_one = f16::new(1.0f32);
        let neg_one = f16::new(-1.0f32);
        let lo_mag = f16::new(0.4528f32);
        let hi_mag = f16::new(1.5104f32);
        let mut sv = Vector::<f16, Const<4>>::empty();
        let mut mv = Vector::<f16, Const<4>>::empty();
        sv.insert(0usize, select((tid & 1usize) != 0usize, neg_one, pos_one));
        sv.insert(1usize, select((tid & 2usize) != 0usize, neg_one, pos_one));
        sv.insert(2usize, select((tid & 4usize) != 0usize, neg_one, pos_one));
        sv.insert(3usize, select((tid & 8usize) != 0usize, neg_one, pos_one));
        mv.insert(0usize, select((tid & 1usize) != 0usize, hi_mag, lo_mag));
        mv.insert(1usize, select((tid & 2usize) != 0usize, hi_mag, lo_mag));
        mv.insert(2usize, select((tid & 4usize) != 0usize, hi_mag, lo_mag));
        mv.insert(3usize, select((tid & 8usize) != 0usize, hi_mag, lo_mag));
        sh_sgn_lut[tid] = sv;
        sh_mag_lut[tid] = mv;
    }
    sync_cube();

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let c_g = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c_u = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let xt_in = tid / 32usize;
    let xk_v = tid % 32usize;
    let tx_v0 = xt_in < cnt;
    let x_row0 = if tx_v0 {
        (tile_meta[tm + 2usize + xt_in * 2usize] as usize) * vec4_k
    } else {
        0usize
    };
    let tx_v1 = (xt_in + 8usize) < cnt;
    let x_row1 = if tx_v1 {
        (tile_meta[tm + 2usize + (xt_in + 8usize) * 2usize] as usize) * vec4_k
    } else {
        0usize
    };
    let sh_x0 = xt_in * 132usize + xk_v * 4usize;
    let sh_x1 = (xt_in + 8usize) * 132usize + xk_v * 4usize;

    let wr_in = tid / 4usize;
    let w_blk_sub = tid % 4usize;
    let g_row = r_base + wr_in;
    let row_valid = g_row < dff_u;
    let rq_idx = g_row / 4usize;
    let sc_sh = ((g_row & 3usize) * 8usize) as u32;
    let row_bp_base = if row_valid {
        bp_base + g_row * bpr * 2usize
    } else {
        0usize
    };
    let row_sc_base = if row_valid {
        sc_base + rq_idx * bpr
    } else {
        0usize
    };
    let w_off = wr_in * 132usize + w_blk_sub * 32usize;
    let k_base_sub = k_grp * 64usize;
    let w_n_base = (wn * 16usize) * 132usize;

    if !tx_v0 {
        let z = f16::new(0.0f32);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x0 + c] = z;
        }
    }
    if !tx_v1 {
        let z = f16::new(0.0f32);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x1 + c] = z;
        }
    }

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_v_base = blk_base * 8usize + xk_v;
        if tx_v0 {
            let xv = x_rot[x_row0 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x0 + c] = f16::cast_from(xv.extract(c));
            }
        }
        if tx_v1 {
            let xv = x_rot[x_row1 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x1 + c] = f16::cast_from(xv.extract(c));
            }
        }

        let blk_idx = blk_base + w_blk_sub;
        dequant_u2_tmac_row32_lut(
            gate_bp,
            gate_sc,
            &mut sh_w,
            &sh_sgn_lut,
            &sh_mag_lut,
            row_valid,
            row_bp_base,
            row_sc_base,
            sc_sh,
            blk_idx,
            w_off,
        );
        sync_cube();

        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_base_sub + k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 132usize), 132u32);
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, 64usize * 132usize),
                132u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_g, &c_g);
        }
        sync_cube();

        dequant_u2_tmac_row32_lut(
            up_bp,
            up_sc,
            &mut sh_w,
            &sh_sgn_lut,
            &sh_mag_lut,
            row_valid,
            row_bp_base,
            row_sc_base,
            sc_sh,
            blk_idx,
            w_off,
        );
        sync_cube();

        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_base_sub + k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 132usize), 132u32);
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, 64usize * 132usize),
                132u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_u, &c_u);
        }
        sync_cube();

        blk_base += 4usize;
    }

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_g,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();
    let p_lo = p * 256usize;
    let p_hi = (p + 4usize) * 256usize;
    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut g2 = 0.0f32;
    let mut g3 = 0.0f32;
    let mut g4 = 0.0f32;
    let mut g5 = 0.0f32;
    let mut g6 = 0.0f32;
    let mut g7 = 0.0f32;
    if k_grp == 0usize {
        g0 = sh_out[p_lo + lane] + sh_out[p_hi + lane];
        g1 = sh_out[p_lo + lane + 32usize] + sh_out[p_hi + lane + 32usize];
        g2 = sh_out[p_lo + lane + 64usize] + sh_out[p_hi + lane + 64usize];
        g3 = sh_out[p_lo + lane + 96usize] + sh_out[p_hi + lane + 96usize];
        g4 = sh_out[p_lo + lane + 128usize] + sh_out[p_hi + lane + 128usize];
        g5 = sh_out[p_lo + lane + 160usize] + sh_out[p_hi + lane + 160usize];
        g6 = sh_out[p_lo + lane + 192usize] + sh_out[p_hi + lane + 192usize];
        g7 = sh_out[p_lo + lane + 224usize] + sh_out[p_hi + lane + 224usize];
    }
    sync_cube();

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_u,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();
    wmma_stage1_tile16_epilogue(
        tile_meta,
        &mut sh_out,
        act_out,
        tm,
        r_base,
        cnt,
        dff_u,
        ku,
        p,
        lane,
        k_grp,
        wn,
        p_lo,
        p_hi,
        g0,
        g1,
        g2,
        g3,
        g4,
        g5,
        g6,
        g7,
        alpha,
        limit,
        fuse_fwht,
        act_kind,
    );
}

/// 16-wave/CU (`29,568 B` LDS -> 2 WGs/CU) `M16 x N64 x K128` Split-K2 hardware WMMA Stage 2 for
/// `U2_TMAC` MoE.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_down_u2_tmac_wmma_tile16_k128_w256_kernel(
    down_bp: &[u32],
    down_sc: &[u32],
    act_rot: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    tile_count: &[u32],
    slot_out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let k_grp = p / 4usize;
    let wn = p % 4usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;

    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 32usize;
    let vec4_k = dff_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 132usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 132usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 256usize);
    let mut sh_sgn_lut = Shared::<[Vector<f16, Const<4>>]>::new_slice(16usize);
    let mut sh_mag_lut = Shared::<[Vector<f16, Const<4>>]>::new_slice(16usize);

    if tid < 16usize {
        let pos_one = f16::new(1.0f32);
        let neg_one = f16::new(-1.0f32);
        let lo_mag = f16::new(0.4528f32);
        let hi_mag = f16::new(1.5104f32);
        let mut sv = Vector::<f16, Const<4>>::empty();
        let mut mv = Vector::<f16, Const<4>>::empty();
        sv.insert(0usize, select((tid & 1usize) != 0usize, neg_one, pos_one));
        sv.insert(1usize, select((tid & 2usize) != 0usize, neg_one, pos_one));
        sv.insert(2usize, select((tid & 4usize) != 0usize, neg_one, pos_one));
        sv.insert(3usize, select((tid & 8usize) != 0usize, neg_one, pos_one));
        mv.insert(0usize, select((tid & 1usize) != 0usize, hi_mag, lo_mag));
        mv.insert(1usize, select((tid & 2usize) != 0usize, hi_mag, lo_mag));
        mv.insert(2usize, select((tid & 4usize) != 0usize, hi_mag, lo_mag));
        mv.insert(3usize, select((tid & 8usize) != 0usize, hi_mag, lo_mag));
        sh_sgn_lut[tid] = sv;
        sh_mag_lut[tid] = mv;
    }
    sync_cube();

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let c_mat = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let xt_in = tid / 32usize;
    let xk_v = tid % 32usize;
    let tx_v0 = xt_in < cnt;
    let sl_0 = if tx_v0 {
        ((tile_meta[tm + 2usize + xt_in * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + xt_in * 2usize] as usize))
            * vec4_k
    } else {
        0usize
    };
    let tx_v1 = (xt_in + 8usize) < cnt;
    let sl_1 = if tx_v1 {
        ((tile_meta[tm + 2usize + (xt_in + 8usize) * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + (xt_in + 8usize) * 2usize] as usize))
            * vec4_k
    } else {
        0usize
    };
    let sh_x0 = xt_in * 132usize + xk_v * 4usize;
    let sh_x1 = (xt_in + 8usize) * 132usize + xk_v * 4usize;

    let wr_in = tid / 4usize;
    let w_blk_sub = tid % 4usize;
    let g_row = r_base + wr_in;
    let row_valid = g_row < h_u;
    let rq_idx = g_row / 4usize;
    let sc_sh = ((g_row & 3usize) * 8usize) as u32;
    let row_bp_base = if row_valid {
        bp_base + g_row * bpr * 2usize
    } else {
        0usize
    };
    let row_sc_base = if row_valid {
        sc_base + rq_idx * bpr
    } else {
        0usize
    };
    let w_off = wr_in * 132usize + w_blk_sub * 32usize;
    let k_base_sub = k_grp * 64usize;
    let w_n_base = (wn * 16usize) * 132usize;

    if !tx_v0 {
        let z = f16::new(0.0f32);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x0 + c] = z;
        }
    }
    if !tx_v1 {
        let z = f16::new(0.0f32);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x1 + c] = z;
        }
    }

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_v_base = blk_base * 8usize + xk_v;
        if tx_v0 {
            let xv = act_rot[sl_0 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x0 + c] = f16::cast_from(xv.extract(c));
            }
        }
        if tx_v1 {
            let xv = act_rot[sl_1 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x1 + c] = f16::cast_from(xv.extract(c));
            }
        }

        let blk_idx = blk_base + w_blk_sub;
        dequant_u2_tmac_row32_lut(
            down_bp,
            down_sc,
            &mut sh_w,
            &sh_sgn_lut,
            &sh_mag_lut,
            row_valid,
            row_bp_base,
            row_sc_base,
            sc_sh,
            blk_idx,
            w_off,
        );
        sync_cube();

        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_base_sub + k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 132usize), 132u32);
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, 64usize * 132usize),
                132u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
        }
        sync_cube();

        blk_base += 4usize;
    }

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();

    if k_grp == 0usize {
        let p_lo = p * 256usize;
        let p_hi = (p + 4usize) * 256usize;
        let out_row_base = r_base + wn * 16usize;
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let lm = idx / 16usize;
            let gr = out_row_base + (idx % 16usize);
            if lm < cnt && gr < h_u {
                let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
                    + (tile_meta[tm + 3usize + lm * 2usize] as usize);
                slot_out[sl * h_u + gr] = sh_out[p_lo + idx] + sh_out[p_hi + idx];
            }
        }
    }
}

/// Stage 1 for `U2_TMAC` 3D packed experts with optional tile scratch, fused FWHT-32, and
/// selectable activation (`0`=SwiGLU, `1`=SwiGLU-OAI, `2`=SiTU, `3`=SwiGLU-Clamped).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u2_tmac_act_ex(
    dev: &UmaDevice,
    gate_bp: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_bp: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    act_scratch: &GpuBuffer,
    act_rot_scratch: Option<&GpuBuffer>,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    p0: f32,
    p1: f32,
    act_kind: u32,
) {
    assert!(
        h.is_multiple_of(32) && d_ff.is_multiple_of(32),
        "moe_stage1_u2_tmac_act requires h % 32 == 0 and d_ff % 32 == 0"
    );
    let pdim = dev.profile.plane_dim.max(32);
    let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 32) * 2;
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let n_slots = batch * k_used;
    let want_fwht = act_rot_scratch.is_some();
    if moe_wmma_tile16_eligible(dev, batch, h, d_ff, k_used, x_rot.len)
        && (1..=3).contains(&act_kind)
    {
        let mut owned_tm = None;
        let mut owned_tc = None;
        let (tm_buf, tc_buf, max_tiles) = prepare_tile16_scratch_and_build(
            dev,
            top_idx,
            tile_scratch,
            false,
            n_slots,
            k_used,
            &mut owned_tm,
            &mut owned_tc,
        );
        let dst = act_rot_scratch.unwrap_or(act_scratch);
        unsafe {
            moe_gate_up_swiglu_oai_u2_tmac_wmma_tile16_k128_w256_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(d_ff.div_ceil(64) as u32, max_tiles as u32, 1),
                CubeDim::new_1d(256),
                gate_bp.as_arg(),
                gate_sc.as_arg(),
                up_bp.as_arg(),
                up_sc.as_arg(),
                x_rot.as_vec4_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                dst.as_arg(),
                d_ff as u32,
                h as u32,
                k_used as u32,
                gu_bp_stride as u32,
                gu_sc_stride as u32,
                p0,
                p1,
                want_fwht,
                act_kind,
            );
        }
        dev.record_launch();
        return;
    }
    unsafe {
        moe_gate_up_swiglu_oai_u2_tmac_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(4) as u32, k_used as u32, batch as u32),
            CubeDim::new_1d(pdim),
            gate_bp.as_arg(),
            gate_sc.as_arg(),
            up_bp.as_arg(),
            up_sc.as_arg(),
            x_rot.as_arg(),
            top_idx.as_arg(),
            act_scratch.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            gu_bp_stride as u32,
            gu_sc_stride as u32,
            p0,
            p1,
            act_kind,
        );
    }
    dev.record_launch();
    if let Some(rot) = act_rot_scratch
        && !std::ptr::eq(act_scratch, rot)
    {
        crate::uma_quant_kernels::fwht_rows_block32(dev, act_scratch, rot, batch * k_used * d_ff);
    }
}

/// Stage 1 for `U2_TMAC` 3D packed experts with selectable activation (`0`=SwiGLU, `1`=SwiGLU-OAI, `2`=SiTU).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u2_tmac_act(
    dev: &UmaDevice,
    gate_bp: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_bp: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_scratch: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    p0: f32,
    p1: f32,
    act_kind: u32,
) {
    moe_stage1_u2_tmac_act_ex(
        dev,
        gate_bp,
        gate_sc,
        up_bp,
        up_sc,
        x_rot,
        top_idx,
        None,
        act_scratch,
        None,
        batch,
        h,
        d_ff,
        k_used,
        p0,
        p1,
        act_kind,
    );
}

/// Stage 2 for `U2_TMAC` 3D packed experts (`down` accumulation from FWHT-rotated `act_rot_scratch`)
/// with optional scratch buffers and Wave32 WMMA `tile16` dispatch.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_u2_tmac_ex(
    dev: &UmaDevice,
    down_bp: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    tiles_prebuilt: bool,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    assert!(
        h.is_multiple_of(32) && d_ff.is_multiple_of(32),
        "moe_stage2_u2_tmac requires h % 32 == 0 and d_ff % 32 == 0"
    );
    let pdim = dev.profile.plane_dim.max(32);
    let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 32) * 2;
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let n_slots = batch * k_used;
    if moe_wmma_tile16_eligible(dev, batch, h, d_ff, k_used, act_rot_scratch.len) {
        let needed_slots = n_slots * h;
        let owned_slot_out;
        let slot_out = match slot_scratch {
            Some(s) if s.len >= needed_slots => s,
            _ => {
                owned_slot_out = dev.empty_f32(needed_slots);
                &owned_slot_out
            }
        };
        let mut owned_tm = None;
        let mut owned_tc = None;
        let (tm_buf, tc_buf, max_tiles) = prepare_tile16_scratch_and_build(
            dev,
            top_idx,
            tile_scratch,
            tiles_prebuilt,
            n_slots,
            k_used,
            &mut owned_tm,
            &mut owned_tc,
        );
        unsafe {
            moe_down_u2_tmac_wmma_tile16_k128_w256_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h.div_ceil(64) as u32, max_tiles as u32, 1),
                CubeDim::new_1d(256),
                down_bp.as_arg(),
                down_sc.as_arg(),
                act_rot_scratch.as_vec4_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                slot_out.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                dn_bp_stride as u32,
                dn_sc_stride as u32,
            );
        }
        dev.record_launch();
        launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
        );
        return;
    }
    unsafe {
        moe_down_weighted_u2_tmac_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(4) as u32, batch as u32, 1),
            CubeDim::new_1d(pdim),
            down_bp.as_arg(),
            down_sc.as_arg(),
            act_rot_scratch.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_bp_stride as u32,
            dn_sc_stride as u32,
            has_shared,
        );
    }
    dev.record_launch();
}

/// Stage 2 for `U2_TMAC` 3D packed experts (`down` accumulation from FWHT-rotated `act_rot_scratch`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_u2_tmac(
    dev: &UmaDevice,
    down_bp: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    moe_stage2_u2_tmac_ex(
        dev,
        down_bp,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        None,
        None,
        false,
        out,
        batch,
        h,
        d_ff,
        k_used,
    );
}

/// Zero-drain GPU MoE forward for `U2_TMAC` 3D packed experts + SwiGLU-OAI.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_u2_tmac(
    dev: &UmaDevice,
    gate_bp: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_bp: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_bp: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_scratch: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
) {
    moe_stage1_u2_tmac_act(
        dev,
        gate_bp,
        gate_sc,
        up_bp,
        up_sc,
        x_rot,
        top_idx,
        act_scratch,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        1u32,
    );
    crate::uma_quant_kernels::fwht_rows_block32(
        dev,
        act_scratch,
        act_rot_scratch,
        batch * k_used * d_ff,
    );
    moe_stage2_u2_tmac(
        dev,
        down_bp,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        out,
        batch,
        h,
        d_ff,
        k_used,
    );
}

// ============================================================================
// Portable Q8_0SoA (f32 ALU) & Direct packed GGML MoE kernels
// ============================================================================

#[cube]
fn moe_q8_0_soa_row_dot(
    qs: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x: &[f32],
    exp_row: usize,
    x_base: usize,
    blocks_per_row: usize,
    vec4s_stride: usize,
    scales_stride_u32: usize,
    lane: usize,
    stride: usize,
) -> f32 {
    let mut partial = 0.0f32;
    let mut b = lane;
    while b < blocks_per_row {
        let p = exp_row * vec4s_stride + b * 2usize;
        let q_lo = qs[p];
        let q_hi = qs[p + 1usize];
        let sw = scales[exp_row * scales_stride_u32 + b / 2usize];
        let d = select((b % 2usize) != 0usize, unpack_f16_hi(sw), unpack_f16_lo(sw));
        let xb = x_base + b * 32usize;
        let mut blk_dot = 0.0f32;
        #[unroll]
        for w in 0..4usize {
            let w0 = q_lo.extract(w);
            let w1 = q_hi.extract(w);
            let k0 = xb + w * 4usize;
            let k1 = xb + 16usize + w * 4usize;
            blk_dot = fma(sign_extend_i8(w0), x[k0], blk_dot);
            blk_dot = fma(sign_extend_i8(w0 >> 8u32), x[k0 + 1usize], blk_dot);
            blk_dot = fma(sign_extend_i8(w0 >> 16u32), x[k0 + 2usize], blk_dot);
            blk_dot = fma(sign_extend_i8(w0 >> 24u32), x[k0 + 3usize], blk_dot);
            blk_dot = fma(sign_extend_i8(w1), x[k1], blk_dot);
            blk_dot = fma(sign_extend_i8(w1 >> 8u32), x[k1 + 1usize], blk_dot);
            blk_dot = fma(sign_extend_i8(w1 >> 16u32), x[k1 + 2usize], blk_dot);
            blk_dot = fma(sign_extend_i8(w1 >> 24u32), x[k1 + 3usize], blk_dot);
        }
        partial = fma(d, blk_dot, partial);
        b += stride;
    }
    partial
}

/// Portable (`f32` ALU) `Q8_0SoA` MoE Stage 1: Gate + Up + SwiGLU -> `out_act[batch * k_used * d_ff]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_stage1_q8_0_soa_f32_kernel(
    gate_qs: &[Vector<u32, Const<4>>],
    gate_sc: &[u32],
    up_qs: &[Vector<u32, Const<4>>],
    up_sc: &[u32],
    x: &[f32],
    top_idx: &[u32],
    out_act: &mut [f32],
    out_up: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    clamp_limit: f32,
    beta: f32,
    linear_beta: f32,
    #[comptime] split_gate_up: bool,
    #[comptime] act_kind: u32,
) {
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let row = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let slot = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let blocks_per_row = h_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let sc_stride = scales_per_row_u32 as usize;

    if row < dff_u {
        let exp_id = top_idx[t * ku + slot] as usize;
        let exp_row = exp_id * dff_u + row;
        let x_base = t * h_u;
        let g_p = moe_q8_0_soa_row_dot(
            gate_qs,
            gate_sc,
            x,
            exp_row,
            x_base,
            blocks_per_row,
            vec4s_stride,
            sc_stride,
            lane,
            stride,
        );
        let u_p = moe_q8_0_soa_row_dot(
            up_qs,
            up_sc,
            x,
            exp_row,
            x_base,
            blocks_per_row,
            vec4s_stride,
            sc_stride,
            lane,
            stride,
        );
        let g_val = plane_sum(g_p);
        let u_val = plane_sum(u_p);
        if lane == 0usize {
            let slot_off = (t * ku + slot) * dff_u + row;
            if split_gate_up {
                out_act[slot_off] = g_val;
                out_up[slot_off] = u_val;
            } else if act_kind == 2u32 {
                out_act[slot_off] = moe_act_val(g_val, u_val, beta, linear_beta, 2u32);
            } else if clamp_limit > 0.0f32 {
                let gc = f32::min(g_val, clamp_limit);
                let uc = f32::clamp(u_val, -clamp_limit, clamp_limit);
                let silu = gc / (1.0f32 + f32::exp(-gc));
                out_act[slot_off] = silu * uc;
            } else {
                let silu = g_val / (1.0f32 + f32::exp(-g_val));
                out_act[slot_off] = silu * u_val;
            }
        }
    }
}

/// Portable (`f32` ALU) `Q8_0SoA` MoE Stage 2: Down-proj weighted reduction -> `out[batch * h]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_stage2_q8_0_soa_f32_kernel(
    down_qs: &[Vector<u32, Const<4>>],
    down_sc: &[u32],
    act_f32: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
) {
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let row = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let t = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let blocks_per_row = dff_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let sc_stride = scales_per_row_u32 as usize;

    if row < h_u {
        let mut acc = 0.0f32;
        for slot in 0..ku {
            let w_ex = top_w[t * ku + slot];
            if w_ex > 0.0f32 {
                let exp_id = top_idx[t * ku + slot] as usize;
                let exp_row = exp_id * h_u + row;
                let a_base = (t * ku + slot) * dff_u;
                let p = moe_q8_0_soa_row_dot(
                    down_qs,
                    down_sc,
                    act_f32,
                    exp_row,
                    a_base,
                    blocks_per_row,
                    vec4s_stride,
                    sc_stride,
                    lane,
                    stride,
                );
                acc = fma(w_ex, plane_sum(p), acc);
            }
        }
        if lane == 0usize {
            out[t * h_u + row] = acc;
        }
    }
}

/// Launch portable (`f32` ALU) `Q8_0SoA` MoE Stage 1 (`Gate + Up + SwiGLU -> f32 act`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_q8_0_soa_f32(
    dev: &UmaDevice,
    gate_qs: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_sc: &GpuBuffer,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    moe_stage1_q8_0_soa_f32_clamped(
        dev,
        gate_qs,
        gate_sc,
        up_qs,
        up_sc,
        x,
        top_idx,
        act_out,
        batch,
        h,
        d_ff,
        k_used,
        qs_row_stride_u32,
        scales_per_row_u32,
        0.0f32,
    );
}

/// Launch portable (`f32` ALU) `Q8_0SoA` MoE Stage 1 (`Gate + Up + clamped SwiGLU -> f32 act`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_q8_0_soa_f32_clamped(
    dev: &UmaDevice,
    gate_qs: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_sc: &GpuBuffer,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    clamp_limit: f32,
) {
    assert!(
        h.is_multiple_of(32) && qs_row_stride_u32.is_multiple_of(4),
        "moe_stage1_q8_0_soa_f32 requires h % 32 == 0 and vec4-aligned qs_row_stride_u32"
    );
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    unsafe {
        moe_stage1_q8_0_soa_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(n_planes) as u32, k_used as u32, batch as u32),
            CubeDim::new_1d(cube_dim),
            gate_qs.as_vec4_arg(),
            gate_sc.as_arg(),
            up_qs.as_vec4_arg(),
            up_sc.as_arg(),
            x.as_arg(),
            top_idx.as_arg(),
            act_out.as_arg(),
            act_out.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            clamp_limit,
            0.0f32,
            0.0f32,
            false,
            0u32,
        );
    }
    dev.record_launch();
}

/// Launch portable (`f32` ALU) `Q8_0SoA` MoE Stage 1 with SiTU activation (`beta`, `linear_beta`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_q8_0_soa_f32_situ(
    dev: &UmaDevice,
    gate_qs: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_sc: &GpuBuffer,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    beta: f32,
    linear_beta: f32,
) {
    assert!(
        h.is_multiple_of(32) && qs_row_stride_u32.is_multiple_of(4),
        "moe_stage1_q8_0_soa_f32_situ requires h % 32 == 0 and vec4-aligned qs_row_stride_u32"
    );
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    unsafe {
        moe_stage1_q8_0_soa_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(n_planes) as u32, k_used as u32, batch as u32),
            CubeDim::new_1d(cube_dim),
            gate_qs.as_vec4_arg(),
            gate_sc.as_arg(),
            up_qs.as_vec4_arg(),
            up_sc.as_arg(),
            x.as_arg(),
            top_idx.as_arg(),
            act_out.as_arg(),
            act_out.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            0.0f32,
            beta,
            linear_beta,
            false,
            2u32,
        );
    }
    dev.record_launch();
}

/// Launch portable (`f32` ALU) `Q8_0SoA` MoE Stage 1 writing separate pre-SwiGLU `gate_out` and `up_out`.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_split_q8_0_soa_f32(
    dev: &UmaDevice,
    gate_qs: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_sc: &GpuBuffer,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    gate_out: &GpuBuffer,
    up_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    assert!(
        h.is_multiple_of(32) && qs_row_stride_u32.is_multiple_of(4),
        "moe_stage1_split_q8_0_soa_f32 requires h % 32 == 0 and vec4-aligned qs_row_stride_u32"
    );
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    unsafe {
        moe_stage1_q8_0_soa_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(n_planes) as u32, k_used as u32, batch as u32),
            CubeDim::new_1d(cube_dim),
            gate_qs.as_vec4_arg(),
            gate_sc.as_arg(),
            up_qs.as_vec4_arg(),
            up_sc.as_arg(),
            x.as_arg(),
            top_idx.as_arg(),
            gate_out.as_arg(),
            up_out.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            0.0f32,
            0.0f32,
            0.0f32,
            true,
            0u32,
        );
    }
    dev.record_launch();
}

/// Launch portable (`f32` ALU) `Q8_0SoA` MoE Stage 2 (`Down weighted -> out`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_q8_0_soa_f32(
    dev: &UmaDevice,
    down_qs: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_f32: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    assert!(
        d_ff.is_multiple_of(32) && qs_row_stride_u32.is_multiple_of(4),
        "moe_stage2_q8_0_soa_f32 requires d_ff % 32 == 0 and vec4-aligned qs_row_stride_u32"
    );
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    unsafe {
        moe_stage2_q8_0_soa_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(n_planes) as u32, batch as u32, 1),
            CubeDim::new_1d(cube_dim),
            down_qs.as_vec4_arg(),
            down_sc.as_arg(),
            act_f32.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
        );
    }
    dev.record_launch();
}

#[cube]
fn moe_read_u8(buf: &[u32], byte_off: usize) -> u32 {
    let bo = byte_off as u32;
    let word_idx = (bo >> 2u32) as usize;
    let shift = (bo & 3u32) * 8u32;
    (buf[word_idx] >> shift) & 0xFFu32
}

#[cube]
fn moe_read_u16(buf: &[u32], byte_off: usize) -> u32 {
    moe_read_u8(buf, byte_off) | (moe_read_u8(buf, byte_off + 1usize) << 8u32)
}

#[cube]
fn moe_read_k4_sc_min(buf: &[u32], sc_off: usize, j: usize) -> (u32, u32) {
    let sc: u32;
    let mn: u32;
    if j < 4usize {
        sc = moe_read_u8(buf, sc_off + j) & 63u32;
        mn = moe_read_u8(buf, sc_off + j + 4usize) & 63u32;
    } else {
        let packed = moe_read_u8(buf, sc_off + j + 4usize);
        sc = (packed & 0x0Fu32) | ((moe_read_u8(buf, sc_off + j - 4usize) >> 6u32) << 4u32);
        mn = (packed >> 4u32) | ((moe_read_u8(buf, sc_off + j) >> 6u32) << 4u32);
    }
    (sc, mn)
}

const GGML_FMT_Q4_K: u32 = 0;
const GGML_FMT_Q5_K: u32 = 1;
const GGML_FMT_Q6_K: u32 = 2;
const GGML_FMT_Q5_0: u32 = 3;
const GGML_FMT_IQ3_XXS: u32 = 4;
const GGML_FMT_IQ4_NL: u32 = 5;
const GGML_FMT_Q5_1: u32 = 6;
const GGML_FMT_Q8_0: u32 = 7;

fn ggml_raw_fmt_code(dt: DType) -> u32 {
    match dt {
        DType::Q4_K => GGML_FMT_Q4_K,
        DType::Q5_K => GGML_FMT_Q5_K,
        DType::Q6_K => GGML_FMT_Q6_K,
        DType::Q5_0 => GGML_FMT_Q5_0,
        DType::IQ3_XXS => GGML_FMT_IQ3_XXS,
        DType::IQ4_NL => GGML_FMT_IQ4_NL,
        DType::Q5_1 => GGML_FMT_Q5_1,
        DType::Q8_0 => GGML_FMT_Q8_0,
        other => panic!("unsupported GgmlRaw MoE dtype {other:?}"),
    }
}

#[cube]
fn moe_unpack_i8_byte(b: u32) -> f32 {
    let v = b & 0xFFu32;
    select(v >= 128u32, f32::cast_from(v) - 256.0f32, f32::cast_from(v))
}

#[cube]
fn moe_read_u16_u16aligned(buf: &[u32], half_off: usize) -> u32 {
    let w = buf[half_off >> 1usize];
    select((half_off & 1usize) != 0usize, w >> 16u32, w & 0xFFFFu32)
}

#[cube]
fn moe_read_u32_u16aligned(buf: &[u32], half_off: usize) -> u32 {
    let wi = half_off >> 1usize;
    let w0 = buf[wi];
    if (half_off & 1usize) != 0usize {
        (w0 >> 16u32) | (buf[wi + 1usize] << 16u32)
    } else {
        w0
    }
}

#[cube]
fn moe_read_u8_u16aligned(buf: &[u32], half_sb: usize, byte_in_blk: usize) -> u32 {
    let h_off = half_sb + (byte_in_blk >> 1usize);
    let u16v = moe_read_u16_u16aligned(buf, h_off);
    select(
        (byte_in_blk & 1usize) != 0usize,
        u16v >> 8u32,
        u16v & 0xFFu32,
    )
}

#[cube]
fn moe_k4_sc_min_chunk(sw0: u32, sw1: u32, sw2: u32, chunk: usize) -> (u32, u32, u32, u32) {
    if chunk == 0usize {
        (
            sw0 & 63u32,
            sw1 & 63u32,
            (sw0 >> 8u32) & 63u32,
            (sw1 >> 8u32) & 63u32,
        )
    } else if chunk == 1usize {
        (
            (sw0 >> 16u32) & 63u32,
            (sw1 >> 16u32) & 63u32,
            (sw0 >> 24u32) & 63u32,
            (sw1 >> 24u32) & 63u32,
        )
    } else if chunk == 2usize {
        (
            (sw2 & 0x0Fu32) | (((sw0 >> 6u32) & 3u32) << 4u32),
            ((sw2 >> 4u32) & 0x0Fu32) | (((sw1 >> 6u32) & 3u32) << 4u32),
            ((sw2 >> 8u32) & 0x0Fu32) | (((sw0 >> 14u32) & 3u32) << 4u32),
            ((sw2 >> 12u32) & 0x0Fu32) | (((sw1 >> 14u32) & 3u32) << 4u32),
        )
    } else {
        (
            ((sw2 >> 16u32) & 0x0Fu32) | (((sw0 >> 22u32) & 3u32) << 4u32),
            ((sw2 >> 20u32) & 0x0Fu32) | (((sw1 >> 22u32) & 3u32) << 4u32),
            ((sw2 >> 24u32) & 0x0Fu32) | (((sw0 >> 30u32) & 3u32) << 4u32),
            ((sw2 >> 28u32) & 0x0Fu32) | (((sw1 >> 30u32) & 3u32) << 4u32),
        )
    }
}

#[cube]
fn moe_q4k_lane_weights(
    raw: &[u32],
    sb_u32: usize,
    b_idx: usize,
    lane_32: usize,
) -> (Vector<f32, Const<4>>, Vector<f32, Const<4>>, usize) {
    let hdr = raw[sb_u32];
    let d = unpack_f16_lo(hdr);
    let dmin = unpack_f16_hi(hdr);
    let sw0 = raw[sb_u32 + 1usize];
    let sw1 = raw[sb_u32 + 2usize];
    let sw2 = raw[sb_u32 + 3usize];
    let chunk = lane_32 / 8usize;
    let ic = lane_32 % 8usize;
    let (sc0, mn0, sc1, mn1) = moe_k4_sc_min_chunk(sw0, sw1, sw2, chunk);
    let dsc0 = d * f32::cast_from(sc0);
    let dmn0 = dmin * f32::cast_from(mn0);
    let dsc1 = d * f32::cast_from(sc1);
    let dmn1 = dmin * f32::cast_from(mn1);
    let qw = raw[sb_u32 + 4usize + lane_32];

    let mut w_lo = Vector::<f32, Const<4>>::new(0.0f32);
    w_lo.insert(0usize, dsc0 * f32::cast_from(qw & 0x0Fu32) - dmn0);
    w_lo.insert(1usize, dsc0 * f32::cast_from((qw >> 8u32) & 0x0Fu32) - dmn0);
    w_lo.insert(
        2usize,
        dsc0 * f32::cast_from((qw >> 16u32) & 0x0Fu32) - dmn0,
    );
    w_lo.insert(
        3usize,
        dsc0 * f32::cast_from((qw >> 24u32) & 0x0Fu32) - dmn0,
    );

    let mut w_hi = Vector::<f32, Const<4>>::new(0.0f32);
    w_hi.insert(0usize, dsc1 * f32::cast_from((qw >> 4u32) & 0x0Fu32) - dmn1);
    w_hi.insert(
        1usize,
        dsc1 * f32::cast_from((qw >> 12u32) & 0x0Fu32) - dmn1,
    );
    w_hi.insert(
        2usize,
        dsc1 * f32::cast_from((qw >> 20u32) & 0x0Fu32) - dmn1,
    );
    w_hi.insert(3usize, dsc1 * f32::cast_from(qw >> 28u32) - dmn1);

    let k0 = b_idx * 256usize + chunk * 64usize + ic * 4usize;
    (w_lo, w_hi, k0)
}

#[cube]
fn moe_octet_dot(
    x: &[f32],
    x_base: usize,
    k0: usize,
    w_lo: Vector<f32, Const<4>>,
    w_hi: Vector<f32, Const<4>>,
    acc: f32,
    #[comptime] fmt: u32,
) -> f32 {
    let p0 = x_base + k0;
    let mut a = fma(w_lo.extract(0usize), x[p0], acc);
    a = fma(w_lo.extract(1usize), x[p0 + 1usize], a);
    a = fma(w_lo.extract(2usize), x[p0 + 2usize], a);
    a = fma(w_lo.extract(3usize), x[p0 + 3usize], a);
    let p1 = p0
        + if fmt == GGML_FMT_Q4_K {
            32usize
        } else if fmt == GGML_FMT_Q5_1 || fmt == GGML_FMT_IQ4_NL {
            16usize
        } else {
            4usize
        };
    a = fma(w_hi.extract(0usize), x[p1], a);
    a = fma(w_hi.extract(1usize), x[p1 + 1usize], a);
    a = fma(w_hi.extract(2usize), x[p1 + 2usize], a);
    fma(w_hi.extract(3usize), x[p1 + 3usize], a)
}

#[cube]
fn moe_q4k_row_dot(
    raw: &[u32],
    x: &[f32],
    exp_row: usize,
    x_base: usize,
    cols_u: usize,
    lane: usize,
    stride: usize,
) -> f32 {
    let mut partial = 0.0f32;
    let blocks = cols_u / 256usize;
    let row_u32 = exp_row * blocks * 36usize;
    let lane_32 = lane % 32usize;
    let n_sub = if stride >= 64usize {
        stride / 32usize
    } else {
        1usize
    };
    let mut b_idx = lane / 32usize;
    while b_idx < blocks {
        let sb_u32 = row_u32 + b_idx * 36usize;
        let (w_lo, w_hi, k0) = moe_q4k_lane_weights(raw, sb_u32, b_idx, lane_32);
        partial = moe_octet_dot(x, x_base, k0, w_lo, w_hi, partial, GGML_FMT_Q4_K);
        b_idx += n_sub;
    }
    partial
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn moe_octet_row_dot_tile8(
    tables: &Shared<[u32]>,
    raw: &[u32],
    x: &[f32],
    exp_row: usize,
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    xb4: usize,
    xb5: usize,
    xb6: usize,
    xb7: usize,
    cnt: usize,
    cols_u: usize,
    lane: usize,
    stride: usize,
    #[comptime] fmt: u32,
) -> (Vector<f32, Const<4>>, Vector<f32, Const<4>>) {
    let mut lo = Vector::<f32, Const<4>>::new(0.0f32);
    let mut hi = Vector::<f32, Const<4>>::new(0.0f32);
    // Decode once per lane and reuse the weights across up to eight tokens.
    let mut octet = lane;
    while octet < cols_u / 8usize {
        let (w_lo, w_hi, k0) = moe_octet_weights(tables, raw, exp_row, cols_u, octet, fmt);
        lo.insert(
            0usize,
            moe_octet_dot(x, xb0, k0, w_lo, w_hi, lo.extract(0usize), fmt),
        );
        if cnt > 1usize {
            lo.insert(
                1usize,
                moe_octet_dot(x, xb1, k0, w_lo, w_hi, lo.extract(1usize), fmt),
            );
        }
        if cnt > 2usize {
            lo.insert(
                2usize,
                moe_octet_dot(x, xb2, k0, w_lo, w_hi, lo.extract(2usize), fmt),
            );
        }
        if cnt > 3usize {
            lo.insert(
                3usize,
                moe_octet_dot(x, xb3, k0, w_lo, w_hi, lo.extract(3usize), fmt),
            );
        }
        if cnt > 4usize {
            hi.insert(
                0usize,
                moe_octet_dot(x, xb4, k0, w_lo, w_hi, hi.extract(0usize), fmt),
            );
        }
        if cnt > 5usize {
            hi.insert(
                1usize,
                moe_octet_dot(x, xb5, k0, w_lo, w_hi, hi.extract(1usize), fmt),
            );
        }
        if cnt > 6usize {
            hi.insert(
                2usize,
                moe_octet_dot(x, xb6, k0, w_lo, w_hi, hi.extract(2usize), fmt),
            );
        }
        if cnt > 7usize {
            hi.insert(
                3usize,
                moe_octet_dot(x, xb7, k0, w_lo, w_hi, hi.extract(3usize), fmt),
            );
        }
        octet += stride;
    }
    (lo, hi)
}

#[cube]
fn moe_tile8_accum_pair(
    x: &[f32],
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    xb4: usize,
    xb5: usize,
    xb6: usize,
    xb7: usize,
    cnt: usize,
    k0: usize,
    k1: usize,
    w0: f32,
    w1: f32,
    lo: Vector<f32, Const<4>>,
    hi: Vector<f32, Const<4>>,
) -> (Vector<f32, Const<4>>, Vector<f32, Const<4>>) {
    let mut r_lo = lo;
    let mut r_hi = hi;
    r_lo.insert(
        0usize,
        fma(w0, x[xb0 + k0], fma(w1, x[xb0 + k1], r_lo.extract(0usize))),
    );
    if cnt > 1usize {
        r_lo.insert(
            1usize,
            fma(w0, x[xb1 + k0], fma(w1, x[xb1 + k1], r_lo.extract(1usize))),
        );
    }
    if cnt > 2usize {
        r_lo.insert(
            2usize,
            fma(w0, x[xb2 + k0], fma(w1, x[xb2 + k1], r_lo.extract(2usize))),
        );
    }
    if cnt > 3usize {
        r_lo.insert(
            3usize,
            fma(w0, x[xb3 + k0], fma(w1, x[xb3 + k1], r_lo.extract(3usize))),
        );
    }
    if cnt > 4usize {
        r_hi.insert(
            0usize,
            fma(w0, x[xb4 + k0], fma(w1, x[xb4 + k1], r_hi.extract(0usize))),
        );
    }
    if cnt > 5usize {
        r_hi.insert(
            1usize,
            fma(w0, x[xb5 + k0], fma(w1, x[xb5 + k1], r_hi.extract(1usize))),
        );
    }
    if cnt > 6usize {
        r_hi.insert(
            2usize,
            fma(w0, x[xb6 + k0], fma(w1, x[xb6 + k1], r_hi.extract(2usize))),
        );
    }
    if cnt > 7usize {
        r_hi.insert(
            3usize,
            fma(w0, x[xb7 + k0], fma(w1, x[xb7 + k1], r_hi.extract(3usize))),
        );
    }
    (r_lo, r_hi)
}

#[cube]
fn moe_q5k_row_dot(
    raw: &[u32],
    x: &[f32],
    exp_row: usize,
    x_base: usize,
    cols_u: usize,
    lane: usize,
    stride: usize,
) -> f32 {
    let mut partial = 0.0f32;
    let blocks = cols_u / 256usize;
    let row_bytes = blocks * 176usize;
    let row_off = exp_row * row_bytes;
    let total_items = blocks * 128usize;
    let mut idx = lane;
    while idx < total_items {
        let b_idx = idx / 128usize;
        let lq = idx % 128usize;
        let sb_off = row_off + b_idx * 176usize;
        let d = unpack_f16_lo(moe_read_u16(raw, sb_off));
        let dmin = unpack_f16_lo(moe_read_u16(raw, sb_off + 2usize));
        let chunk = lq / 32usize;
        let l = lq % 32usize;
        let j0 = chunk * 2usize;
        let (sc0, mn0) = moe_read_k4_sc_min(raw, sb_off + 4usize, j0);
        let (sc1, mn1) = moe_read_k4_sc_min(raw, sb_off + 4usize, j0 + 1usize);
        let qhb = moe_read_u8(raw, sb_off + 16usize + l);
        let qbyte = moe_read_u8(raw, sb_off + 48usize + lq);
        let hi0 = select(((qhb >> (j0 as u32)) & 1u32) != 0u32, 16u32, 0u32);
        let hi1 = select(
            ((qhb >> ((j0 + 1usize) as u32)) & 1u32) != 0u32,
            16u32,
            0u32,
        );
        let w0 = d * f32::cast_from(sc0) * f32::cast_from((qbyte & 0x0Fu32) + hi0)
            - dmin * f32::cast_from(mn0);
        let w1 = d * f32::cast_from(sc1) * f32::cast_from((qbyte >> 4u32) + hi1)
            - dmin * f32::cast_from(mn1);
        let k0 = x_base + b_idx * 256usize + chunk * 64usize + l;
        partial = fma(w0, x[k0], fma(w1, x[k0 + 32usize], partial));
        idx += stride;
    }
    partial
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn moe_q5k_row_dot_tile8(
    raw: &[u32],
    x: &[f32],
    exp_row: usize,
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    xb4: usize,
    xb5: usize,
    xb6: usize,
    xb7: usize,
    cnt: usize,
    cols_u: usize,
    lane: usize,
    stride: usize,
) -> (Vector<f32, Const<4>>, Vector<f32, Const<4>>) {
    let mut lo = Vector::<f32, Const<4>>::new(0.0f32);
    let mut hi = Vector::<f32, Const<4>>::new(0.0f32);
    let blocks = cols_u / 256usize;
    let row_bytes = blocks * 176usize;
    let row_off = exp_row * row_bytes;
    let total_items = blocks * 128usize;
    let mut idx = lane;
    while idx < total_items {
        let b_idx = idx / 128usize;
        let lq = idx % 128usize;
        let sb_off = row_off + b_idx * 176usize;
        let d = unpack_f16_lo(moe_read_u16(raw, sb_off));
        let dmin = unpack_f16_lo(moe_read_u16(raw, sb_off + 2usize));
        let chunk = lq / 32usize;
        let l = lq % 32usize;
        let j0 = chunk * 2usize;
        let (sc0, mn0) = moe_read_k4_sc_min(raw, sb_off + 4usize, j0);
        let (sc1, mn1) = moe_read_k4_sc_min(raw, sb_off + 4usize, j0 + 1usize);
        let qhb = moe_read_u8(raw, sb_off + 16usize + l);
        let qbyte = moe_read_u8(raw, sb_off + 48usize + lq);
        let hi0 = select(((qhb >> (j0 as u32)) & 1u32) != 0u32, 16u32, 0u32);
        let hi1 = select(
            ((qhb >> ((j0 + 1usize) as u32)) & 1u32) != 0u32,
            16u32,
            0u32,
        );
        let w0 = d * f32::cast_from(sc0) * f32::cast_from((qbyte & 0x0Fu32) + hi0)
            - dmin * f32::cast_from(mn0);
        let w1 = d * f32::cast_from(sc1) * f32::cast_from((qbyte >> 4u32) + hi1)
            - dmin * f32::cast_from(mn1);
        let k0 = b_idx * 256usize + chunk * 64usize + l;
        let (nl, nh) = moe_tile8_accum_pair(
            x,
            xb0,
            xb1,
            xb2,
            xb3,
            xb4,
            xb5,
            xb6,
            xb7,
            cnt,
            k0,
            k0 + 32usize,
            w0,
            w1,
            lo,
            hi,
        );
        lo = nl;
        hi = nh;
        idx += stride;
    }
    (lo, hi)
}

#[cube]
fn moe_q6k_lane_weights(
    raw: &[u32],
    half_sb: usize,
    l: usize,
) -> (Vector<f32, Const<4>>, Vector<f32, Const<4>>) {
    let d = unpack_f16_lo(moe_read_u16_u16aligned(raw, half_sb + 104usize));
    let shift_is = ((l / 16usize) * 8usize) as u32;
    let sc_w0 = moe_read_u32_u16aligned(raw, half_sb + 96usize) >> shift_is;
    let sc_w1 = moe_read_u32_u16aligned(raw, half_sb + 98usize) >> shift_is;
    let sc_w2 = moe_read_u32_u16aligned(raw, half_sb + 100usize) >> shift_is;
    let sc_w3 = moe_read_u32_u16aligned(raw, half_sb + 102usize) >> shift_is;

    let ql0 = moe_read_u8_u16aligned(raw, half_sb, l);
    let ql1 = moe_read_u8_u16aligned(raw, half_sb, 32usize + l);
    let ql2 = moe_read_u8_u16aligned(raw, half_sb, 64usize + l);
    let ql3 = moe_read_u8_u16aligned(raw, half_sb, 96usize + l);
    let qh0 = moe_read_u8_u16aligned(raw, half_sb, 128usize + l);
    let qh1 = moe_read_u8_u16aligned(raw, half_sb, 160usize + l);

    let mut w_n0 = Vector::<f32, Const<4>>::new(0.0f32);
    w_n0.insert(
        0usize,
        d * moe_unpack_i8_byte(sc_w0 & 0xFFu32)
            * (f32::cast_from((ql0 & 0x0Fu32) | ((qh0 & 3u32) << 4u32)) - 32.0f32),
    );
    w_n0.insert(
        1usize,
        d * moe_unpack_i8_byte((sc_w0 >> 16u32) & 0xFFu32)
            * (f32::cast_from((ql1 & 0x0Fu32) | (((qh0 >> 2u32) & 3u32) << 4u32)) - 32.0f32),
    );
    w_n0.insert(
        2usize,
        d * moe_unpack_i8_byte(sc_w1 & 0xFFu32)
            * (f32::cast_from((ql0 >> 4u32) | (((qh0 >> 4u32) & 3u32) << 4u32)) - 32.0f32),
    );
    w_n0.insert(
        3usize,
        d * moe_unpack_i8_byte((sc_w1 >> 16u32) & 0xFFu32)
            * (f32::cast_from((ql1 >> 4u32) | (((qh0 >> 6u32) & 3u32) << 4u32)) - 32.0f32),
    );

    let mut w_n1 = Vector::<f32, Const<4>>::new(0.0f32);
    w_n1.insert(
        0usize,
        d * moe_unpack_i8_byte(sc_w2 & 0xFFu32)
            * (f32::cast_from((ql2 & 0x0Fu32) | ((qh1 & 3u32) << 4u32)) - 32.0f32),
    );
    w_n1.insert(
        1usize,
        d * moe_unpack_i8_byte((sc_w2 >> 16u32) & 0xFFu32)
            * (f32::cast_from((ql3 & 0x0Fu32) | (((qh1 >> 2u32) & 3u32) << 4u32)) - 32.0f32),
    );
    w_n1.insert(
        2usize,
        d * moe_unpack_i8_byte(sc_w3 & 0xFFu32)
            * (f32::cast_from((ql2 >> 4u32) | (((qh1 >> 4u32) & 3u32) << 4u32)) - 32.0f32),
    );
    w_n1.insert(
        3usize,
        d * moe_unpack_i8_byte((sc_w3 >> 16u32) & 0xFFu32)
            * (f32::cast_from((ql3 >> 4u32) | (((qh1 >> 6u32) & 3u32) << 4u32)) - 32.0f32),
    );

    (w_n0, w_n1)
}

#[cube]
fn moe_q6k_token_dot(
    x: &[f32],
    x_base: usize,
    b_l: usize,
    w_n0: Vector<f32, Const<4>>,
    w_n1: Vector<f32, Const<4>>,
    acc: f32,
) -> f32 {
    let p = x_base + b_l;
    let mut a = fma(w_n0.extract(0usize), x[p], acc);
    a = fma(w_n0.extract(1usize), x[p + 32usize], a);
    a = fma(w_n0.extract(2usize), x[p + 64usize], a);
    a = fma(w_n0.extract(3usize), x[p + 96usize], a);
    a = fma(w_n1.extract(0usize), x[p + 128usize], a);
    a = fma(w_n1.extract(1usize), x[p + 160usize], a);
    a = fma(w_n1.extract(2usize), x[p + 192usize], a);
    fma(w_n1.extract(3usize), x[p + 224usize], a)
}

#[cube]
fn moe_q6k_row_dot(
    raw: &[u32],
    x: &[f32],
    exp_row: usize,
    x_base: usize,
    cols_u: usize,
    lane: usize,
    stride: usize,
) -> f32 {
    let mut partial = 0.0f32;
    let blocks = cols_u / 256usize;
    let row_halves = exp_row * blocks * 105usize;
    let l = lane % 32usize;
    let n_sub = if stride >= 64usize {
        stride / 32usize
    } else {
        1usize
    };
    let mut b_idx = lane / 32usize;
    while b_idx < blocks {
        let half_sb = row_halves + b_idx * 105usize;
        let (w_n0, w_n1) = moe_q6k_lane_weights(raw, half_sb, l);
        partial = moe_q6k_token_dot(x, x_base, b_idx * 256usize + l, w_n0, w_n1, partial);
        b_idx += n_sub;
    }
    partial
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn moe_q6k_row_dot_tile8(
    raw: &[u32],
    x: &[f32],
    exp_row: usize,
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    xb4: usize,
    xb5: usize,
    xb6: usize,
    xb7: usize,
    cnt: usize,
    cols_u: usize,
    lane: usize,
    stride: usize,
) -> (Vector<f32, Const<4>>, Vector<f32, Const<4>>) {
    let mut lo = Vector::<f32, Const<4>>::new(0.0f32);
    let mut hi = Vector::<f32, Const<4>>::new(0.0f32);
    let blocks = cols_u / 256usize;
    let row_halves = exp_row * blocks * 105usize;
    let l = lane % 32usize;
    let n_sub = if stride >= 64usize {
        stride / 32usize
    } else {
        1usize
    };
    let mut b_idx = lane / 32usize;
    while b_idx < blocks {
        let half_sb = row_halves + b_idx * 105usize;
        let (w_n0, w_n1) = moe_q6k_lane_weights(raw, half_sb, l);
        let b_l = b_idx * 256usize + l;
        lo.insert(
            0usize,
            moe_q6k_token_dot(x, xb0, b_l, w_n0, w_n1, lo.extract(0usize)),
        );
        if cnt > 1usize {
            lo.insert(
                1usize,
                moe_q6k_token_dot(x, xb1, b_l, w_n0, w_n1, lo.extract(1usize)),
            );
        }
        if cnt > 2usize {
            lo.insert(
                2usize,
                moe_q6k_token_dot(x, xb2, b_l, w_n0, w_n1, lo.extract(2usize)),
            );
        }
        if cnt > 3usize {
            lo.insert(
                3usize,
                moe_q6k_token_dot(x, xb3, b_l, w_n0, w_n1, lo.extract(3usize)),
            );
        }
        if cnt > 4usize {
            hi.insert(
                0usize,
                moe_q6k_token_dot(x, xb4, b_l, w_n0, w_n1, hi.extract(0usize)),
            );
        }
        if cnt > 5usize {
            hi.insert(
                1usize,
                moe_q6k_token_dot(x, xb5, b_l, w_n0, w_n1, hi.extract(1usize)),
            );
        }
        if cnt > 6usize {
            hi.insert(
                2usize,
                moe_q6k_token_dot(x, xb6, b_l, w_n0, w_n1, hi.extract(2usize)),
            );
        }
        if cnt > 7usize {
            hi.insert(
                3usize,
                moe_q6k_token_dot(x, xb7, b_l, w_n0, w_n1, hi.extract(3usize)),
            );
        }
        b_idx += n_sub;
    }
    (lo, hi)
}

#[cube]
fn moe_q5_0_row_dot(
    raw: &[u32],
    x: &[f32],
    exp_row: usize,
    x_base: usize,
    cols_u: usize,
    lane: usize,
    stride: usize,
) -> f32 {
    let mut partial = 0.0f32;
    let blocks = cols_u / 32usize;
    let row_bytes = blocks * 22usize;
    let row_off = exp_row * row_bytes;
    let total_items = blocks * 32usize;
    let mut idx = lane;
    while idx < total_items {
        let b_idx = idx / 32usize;
        let el = idx % 32usize;
        let j = el & 15usize;
        let sb_off = row_off + b_idx * 22usize;
        let d = unpack_f16_lo(moe_read_u16(raw, sb_off));
        let qh_byte = moe_read_u8(raw, sb_off + 2usize + (el / 8usize));
        let xh = ((qh_byte >> ((el & 7usize) as u32)) & 1u32) << 4u32;
        let qbyte = moe_read_u8(raw, sb_off + 6usize + j);
        let q_nib = select(el < 16usize, qbyte & 0x0Fu32, qbyte >> 4u32);
        let w = d * (f32::cast_from(q_nib | xh) - 16.0f32);
        partial = fma(w, x[x_base + b_idx * 32usize + el], partial);
        idx += stride;
    }
    partial
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn moe_q5_0_row_dot_tile8(
    raw: &[u32],
    x: &[f32],
    exp_row: usize,
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    xb4: usize,
    xb5: usize,
    xb6: usize,
    xb7: usize,
    cnt: usize,
    cols_u: usize,
    lane: usize,
    stride: usize,
) -> (Vector<f32, Const<4>>, Vector<f32, Const<4>>) {
    let mut lo = Vector::<f32, Const<4>>::new(0.0f32);
    let mut hi = Vector::<f32, Const<4>>::new(0.0f32);
    let blocks = cols_u / 32usize;
    let row_bytes = blocks * 22usize;
    let row_off = exp_row * row_bytes;
    let total_items = blocks * 32usize;
    let mut idx = lane;
    while idx < total_items {
        let b_idx = idx / 32usize;
        let el = idx % 32usize;
        let j = el & 15usize;
        let sb_off = row_off + b_idx * 22usize;
        let d = unpack_f16_lo(moe_read_u16(raw, sb_off));
        let qh_byte = moe_read_u8(raw, sb_off + 2usize + (el / 8usize));
        let xh = ((qh_byte >> ((el & 7usize) as u32)) & 1u32) << 4u32;
        let qbyte = moe_read_u8(raw, sb_off + 6usize + j);
        let q_nib = select(el < 16usize, qbyte & 0x0Fu32, qbyte >> 4u32);
        let w = d * (f32::cast_from(q_nib | xh) - 16.0f32);
        let k0 = b_idx * 32usize + el;
        let (nl, nh) = moe_tile8_accum_pair(
            x, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7, cnt, k0, k0, w, 0.0f32, lo, hi,
        );
        lo = nl;
        hi = nh;
        idx += stride;
    }
    (lo, hi)
}

#[cube]
fn moe_load_iq_tables(tables: &[u32], sh_tables: &mut Shared<[u32]>) {
    let tid = UNIT_POS_X as usize;
    sh_tables[tid] = tables[tid];
    if tid < 16usize {
        sh_tables[256usize + tid] = tables[256usize + tid];
    }
    sync_cube();
}

// Four adjacent values in each vector. IQ3 and Q8 store the two halves
// contiguously. The nibble formats place their high half 16 columns later.
#[cube]
fn moe_octet_weights(
    tables: &Shared<[u32]>,
    raw: &[u32],
    row: usize,
    cols: usize,
    octet: usize,
    #[comptime] fmt: u32,
) -> (Vector<f32, Const<4>>, Vector<f32, Const<4>>, usize) {
    let mut lo = Vector::<f32, Const<4>>::new(0.0f32);
    let mut hi = Vector::<f32, Const<4>>::new(0.0f32);
    if fmt == GGML_FMT_IQ3_XXS {
        let block = (row * (cols / 256usize) + octet / 32usize) * 49usize;
        let group = (octet % 32usize) / 4usize;
        let meta = moe_read_u32_u16aligned(raw, block + 33usize + 2usize * group);
        let d = unpack_f16_lo(moe_read_u16_u16aligned(raw, block));
        let scale = d * (0.25f32 + 0.5f32 * f32::cast_from(meta >> 28u32));
        let code = (meta >> (((octet % 4usize) * 7usize) as u32)) & 127u32;
        let folded = code ^ (code >> 4u32);
        let pair = folded ^ (folded >> 2u32);
        let signs = code | (((pair ^ (pair >> 1u32)) & 1u32) << 7u32);
        let indices = moe_read_u16_u16aligned(raw, block + 1usize + octet % 32usize);
        let low = tables[(indices & 255u32) as usize];
        let high = tables[(indices >> 8u32) as usize];
        #[unroll]
        for j in 0usize..4usize {
            let shift = (8usize * j) as u32;
            let a = f32::cast_from((low >> shift) & 255u32);
            let b = f32::cast_from((high >> shift) & 255u32);
            let bits = signs >> (j as u32);
            lo.insert(j, select(bits & 1u32 != 0u32, -a, a) * scale);
            hi.insert(j, select(bits & 16u32 != 0u32, -b, b) * scale);
        }
        (lo, hi, octet * 8usize)
    } else if fmt == GGML_FMT_Q4_K {
        let block = row * (cols / 256usize) + octet / 32usize;
        moe_q4k_lane_weights(raw, block * 36usize, octet / 32usize, octet % 32usize)
    } else {
        let block = row * (cols / 32usize) + octet / 4usize;
        let word = octet % 4usize;
        if fmt == GGML_FMT_Q8_0 {
            let start = block * 17usize;
            let d = unpack_f16_lo(moe_read_u16_u16aligned(raw, start));
            let a = moe_read_u32_u16aligned(raw, start + 1usize + word * 4usize);
            let b = moe_read_u32_u16aligned(raw, start + 3usize + word * 4usize);
            #[unroll]
            for j in 0usize..4usize {
                let shift = (j * 8usize) as u32;
                lo.insert(j, d * moe_unpack_i8_byte(a >> shift));
                hi.insert(j, d * moe_unpack_i8_byte(b >> shift));
            }
            (lo, hi, octet * 8usize)
        } else {
            if fmt == GGML_FMT_Q5_1 {
                let start = block * 6usize;
                let d = unpack_f16_lo(raw[start]);
                let m = unpack_f16_hi(raw[start]);
                let high = raw[start + 1usize] >> ((word * 4usize) as u32);
                let packed = raw[start + 2usize + word];
                #[unroll]
                for j in 0usize..4usize {
                    let b = packed >> ((j * 8usize) as u32);
                    let bits = high >> (j as u32);
                    lo.insert(
                        j,
                        d * f32::cast_from((b & 15u32) | ((bits & 1u32) << 4u32)) + m,
                    );
                    hi.insert(
                        j,
                        d * f32::cast_from(((b >> 4u32) & 15u32) | ((bits >> 12u32) & 16u32)) + m,
                    );
                }
            } else {
                let start = block * 9usize;
                let d = unpack_f16_lo(moe_read_u16_u16aligned(raw, start));
                let packed = moe_read_u32_u16aligned(raw, start + 1usize + word * 2usize);
                #[unroll]
                for j in 0usize..4usize {
                    let b = packed >> ((j * 8usize) as u32);
                    lo.insert(
                        j,
                        d * moe_unpack_i8_byte(tables[256usize + (b & 15u32) as usize]),
                    );
                    hi.insert(
                        j,
                        d * moe_unpack_i8_byte(tables[256usize + ((b >> 4u32) & 15u32) as usize]),
                    );
                }
            }
            (lo, hi, (octet / 4usize) * 32usize + word * 4usize)
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn moe_ggml_row_dot(
    tables: &Shared<[u32]>,
    raw: &[u32],
    x: &[f32],
    exp_row: usize,
    x_base: usize,
    cols_u: usize,
    lane: usize,
    stride: usize,
    #[comptime] fmt: u32,
) -> f32 {
    if fmt >= GGML_FMT_IQ3_XXS {
        let mut sum = 0.0f32;
        let mut octet = lane;
        while octet < cols_u / 8usize {
            let (lo, hi, start) = moe_octet_weights(tables, raw, exp_row, cols_u, octet, fmt);
            sum = moe_octet_dot(x, x_base, start, lo, hi, sum, fmt);
            octet += stride;
        }
        sum
    } else if fmt == GGML_FMT_Q4_K {
        moe_q4k_row_dot(raw, x, exp_row, x_base, cols_u, lane, stride)
    } else if fmt == GGML_FMT_Q5_K {
        moe_q5k_row_dot(raw, x, exp_row, x_base, cols_u, lane, stride)
    } else if fmt == GGML_FMT_Q6_K {
        moe_q6k_row_dot(raw, x, exp_row, x_base, cols_u, lane, stride)
    } else {
        moe_q5_0_row_dot(raw, x, exp_row, x_base, cols_u, lane, stride)
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn moe_ggml_row_dot_tile8(
    tables: &Shared<[u32]>,
    raw: &[u32],
    x: &[f32],
    exp_row: usize,
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    xb4: usize,
    xb5: usize,
    xb6: usize,
    xb7: usize,
    cnt: usize,
    cols_u: usize,
    lane: usize,
    stride: usize,
    #[comptime] fmt: u32,
) -> (Vector<f32, Const<4>>, Vector<f32, Const<4>>) {
    if fmt == GGML_FMT_Q4_K || fmt >= GGML_FMT_IQ3_XXS {
        moe_octet_row_dot_tile8(
            tables, raw, x, exp_row, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7, cnt, cols_u, lane,
            stride, fmt,
        )
    } else if fmt == GGML_FMT_Q6_K {
        moe_q6k_row_dot_tile8(
            raw, x, exp_row, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7, cnt, cols_u, lane, stride,
        )
    } else if fmt == GGML_FMT_Q5_K {
        moe_q5k_row_dot_tile8(
            raw, x, exp_row, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7, cnt, cols_u, lane, stride,
        )
    } else {
        moe_q5_0_row_dot_tile8(
            raw, x, exp_row, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7, cnt, cols_u, lane, stride,
        )
    }
}

// The fused tensor stores all gate rows followed by all up rows for each expert.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn inkling_gate_up_kernel(
    weights: &[u32],
    input: &[f32],
    indices: &[u32],
    act: &mut [f32],
    h: u32,
    d_ff: u32,
    k: u32,
    beta: f32,
    linear_beta: f32,
) {
    let row = (CUBE_POS_X as usize) * ((CUBE_DIM_X / PLANE_DIM) as usize) + PLANE_POS as usize;
    let slot = CUBE_POS_Y as usize;
    let token = CUBE_POS_Z as usize;
    let width = d_ff as usize;
    if row < width {
        let pick = token * k as usize + slot;
        let gate_row = indices[pick] as usize * (2usize * width) + row;
        let base = token * h as usize;
        let lane = UNIT_POS_PLANE as usize;
        let stride = PLANE_DIM as usize;
        let gate = plane_sum(moe_q5k_row_dot(
            weights, input, gate_row, base, h as usize, lane, stride,
        ));
        let up = plane_sum(moe_q5k_row_dot(
            weights,
            input,
            gate_row + width,
            base,
            h as usize,
            lane,
            stride,
        ));
        if lane == 0usize {
            let sig = 1.0f32 / (1.0f32 + f32::exp(-gate));
            let linear = if linear_beta > 0.0f32 {
                linear_beta * tanh_safe(up / linear_beta)
            } else {
                up
            };
            act[pick * width + row] = beta * tanh_safe(gate / beta) * sig * linear;
        }
    }
}

/// Apply the packed Q5_K gate and up projections and SiTu for the selected experts.
#[allow(clippy::too_many_arguments)]
pub fn inkling_gate_up(
    dev: &UmaDevice,
    weights: &GpuBuffer,
    input: &GpuBuffer,
    indices: &GpuBuffer,
    act: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k: usize,
    beta: f32,
    linear_beta: f32,
) {
    assert!(h.is_multiple_of(256) && indices.len >= batch * k && act.len >= batch * k * d_ff);
    let planes = (256 / dev.profile.plane_dim.clamp(16, 64)) as usize;
    unsafe {
        inkling_gate_up_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(planes) as u32, k as u32, batch as u32),
            CubeDim::new_1d(256),
            weights.as_arg(),
            input.as_arg(),
            indices.as_arg(),
            act.as_arg(),
            h as u32,
            d_ff as u32,
            k as u32,
            beta,
            linear_beta,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_stage1_ggml_raw_kernel(
    tables: &[u32],
    gate_raw: &[u32],
    up_raw: &[u32],
    x: &[f32],
    top_idx: &[u32],
    out_act: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    clamp_limit: f32,
    #[comptime] gate_fmt: u32,
    #[comptime] up_fmt: u32,
) {
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let row = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let slot = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;

    let mut sh_tables = Shared::<[u32]>::new_slice(272usize);
    if comptime!(
        gate_fmt == GGML_FMT_IQ3_XXS
            || gate_fmt == GGML_FMT_IQ4_NL
            || up_fmt == GGML_FMT_IQ3_XXS
            || up_fmt == GGML_FMT_IQ4_NL
    ) {
        moe_load_iq_tables(tables, &mut sh_tables);
    }

    if row < dff_u {
        let exp_id = top_idx[t * ku + slot] as usize;
        let exp_row = exp_id * dff_u + row;
        let x_base = t * h_u;
        let g_p = moe_ggml_row_dot(
            &sh_tables, gate_raw, x, exp_row, x_base, h_u, lane, stride, gate_fmt,
        );
        let u_p = moe_ggml_row_dot(
            &sh_tables, up_raw, x, exp_row, x_base, h_u, lane, stride, up_fmt,
        );
        let g_raw = plane_sum(g_p);
        let u_raw = plane_sum(u_p);
        if lane == 0usize {
            let g_val = select(clamp_limit > 0.0f32, f32::min(g_raw, clamp_limit), g_raw);
            let u_val = select(
                clamp_limit > 0.0f32,
                f32::clamp(u_raw, -clamp_limit, clamp_limit),
                u_raw,
            );
            let silu = g_val / (1.0f32 + f32::exp(-g_val));
            out_act[(t * ku + slot) * dff_u + row] = silu * u_val;
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_stage2_ggml_raw_kernel(
    tables: &[u32],
    down_raw: &[u32],
    act_f32: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    #[comptime] down_fmt: u32,
) {
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let row = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let t = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;

    let mut sh_tables = Shared::<[u32]>::new_slice(272usize);
    if comptime!(down_fmt == GGML_FMT_IQ3_XXS || down_fmt == GGML_FMT_IQ4_NL) {
        moe_load_iq_tables(tables, &mut sh_tables);
    }

    if row < h_u {
        let mut acc = 0.0f32;
        for slot in 0..ku {
            let w_ex = top_w[t * ku + slot];
            if w_ex > 0.0f32 {
                let exp_id = top_idx[t * ku + slot] as usize;
                let exp_row = exp_id * h_u + row;
                let a_base = (t * ku + slot) * dff_u;
                let p = moe_ggml_row_dot(
                    &sh_tables, down_raw, act_f32, exp_row, a_base, dff_u, lane, stride, down_fmt,
                );
                acc = fma(w_ex, plane_sum(p), acc);
            }
        }
        if lane == 0usize {
            out[t * h_u + row] = acc;
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_stage2_ggml_raw_split_kernel(
    tables: &[u32],
    down_raw: &[u32],
    act_f32: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    slot_out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    #[comptime] down_fmt: u32,
) {
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let row = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let slot = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;

    let mut sh_tables = Shared::<[u32]>::new_slice(272usize);
    if comptime!(down_fmt == GGML_FMT_IQ3_XXS || down_fmt == GGML_FMT_IQ4_NL) {
        moe_load_iq_tables(tables, &mut sh_tables);
    }

    if row < h_u {
        let idx = t * ku + slot;
        let w_ex = top_w[idx];
        let mut p = 0.0f32;
        if w_ex > 0.0f32 {
            let exp_id = top_idx[idx] as usize;
            let exp_row = exp_id * h_u + row;
            let a_base = idx * dff_u;
            p = moe_ggml_row_dot(
                &sh_tables, down_raw, act_f32, exp_row, a_base, dff_u, lane, stride, down_fmt,
            );
        }
        let s = plane_sum(p);
        if lane == 0usize {
            slot_out[idx * h_u + row] = w_ex * s;
        }
    }
}

#[cube(launch_unchecked)]
fn moe_reduce_slots_kernel(slot_out: &[f32], out: &mut [f32], batch: u32, h: u32, k_used: u32) {
    let idx = ABSOLUTE_POS as usize;
    let h_u = h as usize;
    let total = (batch as usize) * h_u;
    if idx < total {
        let t = idx / h_u;
        let d = idx % h_u;
        let ku = k_used as usize;
        let mut acc = 0.0f32;
        for s in 0..ku {
            acc += slot_out[(t * ku + s) * h_u + d];
        }
        out[idx] = acc;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_stage1_ggml_raw_grouped_kernel(
    tables: &[u32],
    gate_raw: &[u32],
    up_raw: &[u32],
    x: &[f32],
    sorted_tok: &[u32],
    expert_offsets: &[u32],
    grouped_act: &mut [f32],
    d_ff: u32,
    h: u32,
    clamp_limit: f32,
    #[comptime] gate_fmt: u32,
    #[comptime] up_fmt: u32,
) {
    let mut sh_tables = Shared::<[u32]>::new_slice(272usize);
    if comptime!(
        gate_fmt == GGML_FMT_IQ3_XXS
            || gate_fmt == GGML_FMT_IQ4_NL
            || up_fmt == GGML_FMT_IQ3_XXS
            || up_fmt == GGML_FMT_IQ4_NL
    ) {
        moe_load_iq_tables(tables, &mut sh_tables);
    }
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let row = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let dff_u = d_ff as usize;
    if row >= dff_u {
        terminate!();
    }
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let h_u = h as usize;
    let exp_row = ex * dff_u + row;

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 8usize { 8usize } else { rem };
        let xb0 = (sorted_tok[m_base] as usize) * h_u;
        let xb1 = if cnt > 1usize {
            (sorted_tok[m_base + 1usize] as usize) * h_u
        } else {
            0usize
        };
        let xb2 = if cnt > 2usize {
            (sorted_tok[m_base + 2usize] as usize) * h_u
        } else {
            0usize
        };
        let xb3 = if cnt > 3usize {
            (sorted_tok[m_base + 3usize] as usize) * h_u
        } else {
            0usize
        };
        let xb4 = if cnt > 4usize {
            (sorted_tok[m_base + 4usize] as usize) * h_u
        } else {
            0usize
        };
        let xb5 = if cnt > 5usize {
            (sorted_tok[m_base + 5usize] as usize) * h_u
        } else {
            0usize
        };
        let xb6 = if cnt > 6usize {
            (sorted_tok[m_base + 6usize] as usize) * h_u
        } else {
            0usize
        };
        let xb7 = if cnt > 7usize {
            (sorted_tok[m_base + 7usize] as usize) * h_u
        } else {
            0usize
        };

        let (gp_lo, gp_hi) = moe_ggml_row_dot_tile8(
            &sh_tables, gate_raw, x, exp_row, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7, cnt, h_u,
            lane, stride, gate_fmt,
        );
        let (up_lo, up_hi) = moe_ggml_row_dot_tile8(
            &sh_tables, up_raw, x, exp_row, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7, cnt, h_u, lane,
            stride, up_fmt,
        );

        let g0 = plane_sum(gp_lo.extract(0usize));
        let g1 = plane_sum(gp_lo.extract(1usize));
        let g2 = plane_sum(gp_lo.extract(2usize));
        let g3 = plane_sum(gp_lo.extract(3usize));
        let g4 = plane_sum(gp_hi.extract(0usize));
        let g5 = plane_sum(gp_hi.extract(1usize));
        let g6 = plane_sum(gp_hi.extract(2usize));
        let g7 = plane_sum(gp_hi.extract(3usize));

        let u0 = plane_sum(up_lo.extract(0usize));
        let u1 = plane_sum(up_lo.extract(1usize));
        let u2 = plane_sum(up_lo.extract(2usize));
        let u3 = plane_sum(up_lo.extract(3usize));
        let u4 = plane_sum(up_hi.extract(0usize));
        let u5 = plane_sum(up_hi.extract(1usize));
        let u6 = plane_sum(up_hi.extract(2usize));
        let u7 = plane_sum(up_hi.extract(3usize));

        if lane == 0usize {
            for k in 0..cnt {
                let g_raw = select(
                    k < 4usize,
                    select(
                        k == 0usize,
                        g0,
                        select(k == 1usize, g1, select(k == 2usize, g2, g3)),
                    ),
                    select(
                        k == 4usize,
                        g4,
                        select(k == 5usize, g5, select(k == 6usize, g6, g7)),
                    ),
                );
                let u_raw = select(
                    k < 4usize,
                    select(
                        k == 0usize,
                        u0,
                        select(k == 1usize, u1, select(k == 2usize, u2, u3)),
                    ),
                    select(
                        k == 4usize,
                        u4,
                        select(k == 5usize, u5, select(k == 6usize, u6, u7)),
                    ),
                );
                let g_val = select(clamp_limit > 0.0f32, f32::min(g_raw, clamp_limit), g_raw);
                let u_val = select(
                    clamp_limit > 0.0f32,
                    f32::clamp(u_raw, -clamp_limit, clamp_limit),
                    u_raw,
                );
                let silu = g_val / (1.0f32 + f32::exp(-g_val));
                grouped_act[(m_base + k) * dff_u + row] = silu * u_val;
            }
        }
        m_base += cnt;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_stage2_ggml_raw_grouped_kernel(
    tables: &[u32],
    down_raw: &[u32],
    grouped_act: &[f32],
    sorted_w: &[f32],
    expert_offsets: &[u32],
    grouped_out: &mut [f32],
    h: u32,
    d_ff: u32,
    #[comptime] down_fmt: u32,
) {
    let mut sh_tables = Shared::<[u32]>::new_slice(272usize);
    if comptime!(down_fmt == GGML_FMT_IQ3_XXS || down_fmt == GGML_FMT_IQ4_NL) {
        moe_load_iq_tables(tables, &mut sh_tables);
    }
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let row = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let h_u = h as usize;
    if row >= h_u {
        terminate!();
    }
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let dff_u = d_ff as usize;
    let exp_row = ex * h_u + row;

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 8usize { 8usize } else { rem };
        let ab0 = m_base * dff_u;
        let ab1 = (m_base + 1usize) * dff_u;
        let ab2 = (m_base + 2usize) * dff_u;
        let ab3 = (m_base + 3usize) * dff_u;
        let ab4 = (m_base + 4usize) * dff_u;
        let ab5 = (m_base + 5usize) * dff_u;
        let ab6 = (m_base + 6usize) * dff_u;
        let ab7 = (m_base + 7usize) * dff_u;

        let (p_lo, p_hi) = moe_ggml_row_dot_tile8(
            &sh_tables,
            down_raw,
            grouped_act,
            exp_row,
            ab0,
            ab1,
            ab2,
            ab3,
            ab4,
            ab5,
            ab6,
            ab7,
            cnt,
            dff_u,
            lane,
            stride,
            down_fmt,
        );

        let d0 = plane_sum(p_lo.extract(0usize));
        let d1 = plane_sum(p_lo.extract(1usize));
        let d2 = plane_sum(p_lo.extract(2usize));
        let d3 = plane_sum(p_lo.extract(3usize));
        let d4 = plane_sum(p_hi.extract(0usize));
        let d5 = plane_sum(p_hi.extract(1usize));
        let d6 = plane_sum(p_hi.extract(2usize));
        let d7 = plane_sum(p_hi.extract(3usize));

        if lane == 0usize {
            for k in 0..cnt {
                let d_val = select(
                    k < 4usize,
                    select(
                        k == 0usize,
                        d0,
                        select(k == 1usize, d1, select(k == 2usize, d2, d3)),
                    ),
                    select(
                        k == 4usize,
                        d4,
                        select(k == 5usize, d5, select(k == 6usize, d6, d7)),
                    ),
                );
                let sp = m_base + k;
                grouped_out[sp * h_u + row] = d_val * sorted_w[sp];
            }
        }
        m_base += cnt;
    }
}

/// Launch direct packed GGML MoE Stage 1 (`Gate + Up + SwiGLU -> f32 act`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_ggml_raw(
    dev: &UmaDevice,
    gate_raw: &GpuBuffer,
    gate_dtype: DType,
    up_raw: &GpuBuffer,
    up_dtype: DType,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    moe_stage1_ggml_raw_clamped(
        dev, gate_raw, gate_dtype, up_raw, up_dtype, x, top_idx, act_out, batch, h, d_ff, k_used,
        0.0,
    );
}

/// Launch direct packed GGML MoE Stage 1 with optional SwiGLU clamping
/// (`clamp_limit > 0.0`: `gate = min(gate, limit)`, `up = clamp(up, -limit, limit)`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_ggml_raw_clamped(
    dev: &UmaDevice,
    gate_raw: &GpuBuffer,
    gate_dtype: DType,
    up_raw: &GpuBuffer,
    up_dtype: DType,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    clamp_limit: f32,
) {
    assert!(
        h.is_multiple_of(gate_dtype.block_size()) && h.is_multiple_of(up_dtype.block_size()),
        "moe_stage1_ggml_raw requires h divisible by block_size (h={h}, gate={gate_dtype:?}, up={up_dtype:?})"
    );
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    let gate_fmt = ggml_raw_fmt_code(gate_dtype);
    let up_fmt = ggml_raw_fmt_code(up_dtype);
    unsafe {
        moe_stage1_ggml_raw_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(n_planes) as u32, k_used as u32, batch as u32),
            CubeDim::new_1d(cube_dim),
            dev.iq_tables().as_arg(),
            gate_raw.as_arg(),
            up_raw.as_arg(),
            x.as_arg(),
            top_idx.as_arg(),
            act_out.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            clamp_limit,
            gate_fmt,
            up_fmt,
        );
    }
    dev.record_launch();
}

/// Launch direct packed GGML MoE Stage 2 (`Down weighted -> out`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_ggml_raw(
    dev: &UmaDevice,
    down_raw: &GpuBuffer,
    down_dtype: DType,
    act_f32: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    moe_stage2_ggml_raw_with_scratch(
        dev, down_raw, down_dtype, act_f32, top_idx, top_w, out, None, batch, h, d_ff, k_used,
    );
}

/// Launch direct GGML Stage 2 using split-slot parallelism when `slot_scratch` is supplied.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_ggml_raw_with_scratch(
    dev: &UmaDevice,
    down_raw: &GpuBuffer,
    down_dtype: DType,
    act_f32: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    out: &GpuBuffer,
    slot_scratch: Option<&GpuBuffer>,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    assert!(
        d_ff.is_multiple_of(down_dtype.block_size()),
        "moe_stage2_ggml_raw requires d_ff divisible by block_size (d_ff={d_ff}, down={down_dtype:?})"
    );
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    let down_fmt = ggml_raw_fmt_code(down_dtype);
    let needed_slot = batch * k_used * h;
    if let Some(ss) = slot_scratch
        && batch <= 4
        && k_used >= 8
        && ss.len >= needed_slot
    {
        unsafe {
            moe_stage2_ggml_raw_split_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h.div_ceil(n_planes) as u32, k_used as u32, batch as u32),
                CubeDim::new_1d(cube_dim),
                dev.iq_tables().as_arg(),
                down_raw.as_arg(),
                act_f32.as_arg(),
                top_idx.as_arg(),
                top_w.as_arg(),
                ss.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                down_fmt,
            );
            moe_reduce_slots_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static((batch * h).div_ceil(256) as u32, 1, 1),
                CubeDim::new_1d(256),
                ss.as_arg(),
                out.as_arg(),
                batch as u32,
                h as u32,
                k_used as u32,
            );
        }
        dev.record_launch();
        dev.record_launch();
        return;
    }
    unsafe {
        moe_stage2_ggml_raw_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(n_planes) as u32, batch as u32, 1),
            CubeDim::new_1d(cube_dim),
            dev.iq_tables().as_arg(),
            down_raw.as_arg(),
            act_f32.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            down_fmt,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
fn moe_forward_ggml_raw_grouped_impl(
    dev: &UmaDevice,
    gate_raw: &GpuBuffer,
    gate_dtype: DType,
    up_raw: &GpuBuffer,
    up_dtype: DType,
    down_raw: &GpuBuffer,
    down_dtype: DType,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_act: &GpuBuffer,
    grouped_out: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    clamp_limit: f32,
) {
    assert!(
        n_experts <= MAX_EXPERTS_GPU && k_used <= MAX_TOPK_GPU && k_used <= n_experts,
        "moe_forward_ggml_raw_grouped: invalid config n_experts={n_experts}, k_used={k_used}"
    );
    assert!(
        h.is_multiple_of(gate_dtype.block_size())
            && h.is_multiple_of(up_dtype.block_size())
            && d_ff.is_multiple_of(down_dtype.block_size()),
        "moe_forward_ggml_raw_grouped: dimensions must align to GGML block sizes"
    );
    let total_slots = batch * k_used;
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    let gate_fmt = ggml_raw_fmt_code(gate_dtype);
    let up_fmt = ggml_raw_fmt_code(up_dtype);
    let down_fmt = ggml_raw_fmt_code(down_dtype);
    let (sh_out_buf, sh_gate_buf, has_shared) = match shared_out {
        Some((s_out, s_gate)) => (s_out, s_gate, true),
        None => (grouped_out, grouped_out, false),
    };

    unsafe {
        moe_bucket_sort_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(256),
            top_idx.as_arg(),
            top_w.as_arg(),
            expert_offsets.as_arg(),
            sorted_tok.as_arg(),
            sorted_w.as_arg(),
            slot_to_sorted.as_arg(),
            total_slots as u32,
            n_experts as u32,
            k_used as u32,
        );
        moe_stage1_ggml_raw_grouped_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(n_planes) as u32, n_experts as u32, 1),
            CubeDim::new_1d(cube_dim),
            dev.iq_tables().as_arg(),
            gate_raw.as_arg(),
            up_raw.as_arg(),
            x.as_arg(),
            sorted_tok.as_arg(),
            expert_offsets.as_arg(),
            grouped_act.as_arg(),
            d_ff as u32,
            h as u32,
            clamp_limit,
            gate_fmt,
            up_fmt,
        );
        moe_stage2_ggml_raw_grouped_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(n_planes) as u32, n_experts as u32, 1),
            CubeDim::new_1d(cube_dim),
            dev.iq_tables().as_arg(),
            down_raw.as_arg(),
            grouped_act.as_arg(),
            sorted_w.as_arg(),
            expert_offsets.as_arg(),
            grouped_out.as_arg(),
            h as u32,
            d_ff as u32,
            down_fmt,
        );
        moe_scatter_reduce_shared_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static((batch * h).div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            grouped_out.as_arg(),
            slot_to_sorted.as_arg(),
            sh_out_buf.as_arg(),
            sh_gate_buf.as_arg(),
            out.as_arg(),
            batch as u32,
            h as u32,
            k_used as u32,
            has_shared,
        );
    }
    dev.record_launch();
    dev.record_launch();
    dev.record_launch();
    dev.record_launch();
}

/// Bucket-sorted, 8-token register-tiled packed GGML MoE prefill forward.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_ggml_raw_grouped_clamped(
    dev: &UmaDevice,
    gate_raw: &GpuBuffer,
    gate_dtype: DType,
    up_raw: &GpuBuffer,
    up_dtype: DType,
    down_raw: &GpuBuffer,
    down_dtype: DType,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_act: &GpuBuffer,
    grouped_out: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    clamp_limit: f32,
) {
    moe_forward_ggml_raw_grouped_impl(
        dev,
        gate_raw,
        gate_dtype,
        up_raw,
        up_dtype,
        down_raw,
        down_dtype,
        x,
        top_idx,
        top_w,
        expert_offsets,
        sorted_tok,
        sorted_w,
        slot_to_sorted,
        grouped_act,
        grouped_out,
        None,
        out,
        batch,
        n_experts,
        h,
        d_ff,
        k_used,
        clamp_limit,
    );
}

// ============================================================================
// MoE-Spec Expert Budget Pruning & Canonical `.dubu-shard` v3 MoE Kernels
// ============================================================================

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

impl Default for MoESpecBudgetConfig {
    fn default() -> Self {
        Self {
            expert_budget: 4,
            renormalize_weights: true,
        }
    }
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

#[cube]
fn v3_moe_vec4_lane(v: Vector<u32, Const<4>>, lane: usize) -> u32 {
    if lane == 0usize {
        v.extract(0usize)
    } else if lane == 1usize {
        v.extract(1usize)
    } else if lane == 2usize {
        v.extract(2usize)
    } else {
        v.extract(3usize)
    }
}

/// Stage-1 Row-Quad `vec4<u32>` MoE kernel for `U2_I8` (`is_u3 = false`) and `U3_SLICED` (`is_u3 = true`).
/// Wave32/Wave64 portable with zero SMEM LUTs and zero `v_mul_lo_u32`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_stage1_v3_rowquad_kernel(
    gate_b2: &[Vector<u32, Const<4>>],
    gate_b1: &[Vector<u32, Const<4>>],
    gate_sc: &[u32],
    up_b2: &[Vector<u32, Const<4>>],
    up_b1: &[Vector<u32, Const<4>>],
    up_sc: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    top_idx: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    gu_b2_stride: u32,
    gu_b1_stride: u32,
    gu_sc_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
    #[comptime] is_u3: bool,
    #[comptime] fuse_fwht: bool,
) {
    let n_planes = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let plane_in_cube = PLANE_POS as usize;
    let rq = (CUBE_POS_X as usize) * n_planes + plane_in_cube;
    let slot = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let d_ff_u = d_ff as usize;
    let h_u = h as usize;
    let bpr = h_u / 32usize;
    let row0 = rq * 4usize;

    let mut sh_fwht = Shared::<[f32]>::new_slice(32usize);

    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut g2 = 0.0f32;
    let mut g3 = 0.0f32;
    let mut u0 = 0.0f32;
    let mut u1 = 0.0f32;
    let mut u2 = 0.0f32;
    let mut u3 = 0.0f32;

    if row0 < d_ff_u {
        let exp = top_idx[slot] as usize;
        let tok = slot / (k_used as usize);
        let gb2_off = exp * (gu_b2_stride as usize);
        let gb1_off = exp * (gu_b1_stride as usize);
        let gsc_off = exp * (gu_sc_stride as usize);
        let x_vec4_base = tok * (h_u / 4usize);

        let mut b_idx = lane;
        while b_idx < bpr {
            let gsp = gate_sc[gsc_off + rq * bpr + b_idx];
            let usp = up_sc[gsc_off + rq * bpr + b_idx];
            let gs0 = unpack_ue5m3(gsp);
            let gs1 = unpack_ue5m3(gsp >> 8u32);
            let gs2 = unpack_ue5m3(gsp >> 16u32);
            let gs3 = unpack_ue5m3(gsp >> 24u32);
            let us0 = unpack_ue5m3(usp);
            let us1 = unpack_ue5m3(usp >> 8u32);
            let us2 = unpack_ue5m3(usp >> 16u32);
            let us3 = unpack_ue5m3(usp >> 24u32);

            let mut gd0 = 0.0f32;
            let mut gd1 = 0.0f32;
            let mut gd2 = 0.0f32;
            let mut gd3 = 0.0f32;
            let mut ud0 = 0.0f32;
            let mut ud1 = 0.0f32;
            let mut ud2 = 0.0f32;
            let mut ud3 = 0.0f32;
            let mut sum_x = 0.0f32;

            let mut g_b1_v = Vector::new(0u32);
            let mut u_b1_v = Vector::new(0u32);
            if comptime!(is_u3) {
                g_b1_v = gate_b1[gb1_off + rq * bpr + b_idx];
                u_b1_v = up_b1[gb1_off + rq * bpr + b_idx];
            }

            #[unroll]
            for half in 0..2usize {
                let gb2_v = gate_b2[gb2_off + (rq * bpr + b_idx) * 2usize + half];
                let ub2_v = up_b2[gb2_off + (rq * bpr + b_idx) * 2usize + half];
                #[unroll]
                for q in 0..4usize {
                    let xv = x_rot[x_vec4_base + b_idx * 8usize + half * 4usize + q];
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    sum_x += xf0 + xf1 + xf2 + xf3;
                    let sh2 = (q * 8usize) as u32;
                    let sh1 = (half * 16usize + q * 4usize) as u32;

                    #[unroll]
                    for r in 0..4usize {
                        let g2w = v3_moe_vec4_lane(gb2_v, r) >> sh2;
                        let u2w = v3_moe_vec4_lane(ub2_v, r) >> sh2;
                        let mut gq0 = g2w & 3u32;
                        let mut gq1 = (g2w >> 2u32) & 3u32;
                        let mut gq2 = (g2w >> 4u32) & 3u32;
                        let mut gq3 = (g2w >> 6u32) & 3u32;
                        let mut uq0 = u2w & 3u32;
                        let mut uq1 = (u2w >> 2u32) & 3u32;
                        let mut uq2 = (u2w >> 4u32) & 3u32;
                        let mut uq3 = (u2w >> 6u32) & 3u32;
                        if comptime!(is_u3) {
                            let g1w = v3_moe_vec4_lane(g_b1_v, r) >> sh1;
                            let u1w = v3_moe_vec4_lane(u_b1_v, r) >> sh1;
                            gq0 = (gq0 << 1u32) | (g1w & 1u32);
                            gq1 = (gq1 << 1u32) | ((g1w >> 1u32) & 1u32);
                            gq2 = (gq2 << 1u32) | ((g1w >> 2u32) & 1u32);
                            gq3 = (gq3 << 1u32) | ((g1w >> 3u32) & 1u32);
                            uq0 = (uq0 << 1u32) | (u1w & 1u32);
                            uq1 = (uq1 << 1u32) | ((u1w >> 1u32) & 1u32);
                            uq2 = (uq2 << 1u32) | ((u1w >> 2u32) & 1u32);
                            uq3 = (uq3 << 1u32) | ((u1w >> 3u32) & 1u32);
                        }
                        let gdot = fma(
                            crate::uma_quant_v3_kernels::u32_to_f32_magic(gq3),
                            xf3,
                            fma(
                                crate::uma_quant_v3_kernels::u32_to_f32_magic(gq2),
                                xf2,
                                fma(
                                    crate::uma_quant_v3_kernels::u32_to_f32_magic(gq1),
                                    xf1,
                                    crate::uma_quant_v3_kernels::u32_to_f32_magic(gq0) * xf0,
                                ),
                            ),
                        );
                        let udot = fma(
                            crate::uma_quant_v3_kernels::u32_to_f32_magic(uq3),
                            xf3,
                            fma(
                                crate::uma_quant_v3_kernels::u32_to_f32_magic(uq2),
                                xf2,
                                fma(
                                    crate::uma_quant_v3_kernels::u32_to_f32_magic(uq1),
                                    xf1,
                                    crate::uma_quant_v3_kernels::u32_to_f32_magic(uq0) * xf0,
                                ),
                            ),
                        );
                        if r == 0usize {
                            gd0 += gdot;
                            ud0 += udot;
                        } else if r == 1usize {
                            gd1 += gdot;
                            ud1 += udot;
                        } else if r == 2usize {
                            gd2 += gdot;
                            ud2 += udot;
                        } else {
                            gd3 += gdot;
                            ud3 += udot;
                        }
                    }
                }
            }
            let mut bias = 1.5f32 * sum_x;
            if comptime!(is_u3) {
                bias = 3.5f32 * sum_x;
            }
            g0 = fma(gs0, gd0 - bias, g0);
            g1 = fma(gs1, gd1 - bias, g1);
            g2 = fma(gs2, gd2 - bias, g2);
            g3 = fma(gs3, gd3 - bias, g3);
            u0 = fma(us0, ud0 - bias, u0);
            u1 = fma(us1, ud1 - bias, u1);
            u2 = fma(us2, ud2 - bias, u2);
            u3 = fma(us3, ud3 - bias, u3);
            b_idx += stride;
        }
    }

    let rg0 = plane_sum(g0);
    let rg1 = plane_sum(g1);
    let rg2 = plane_sum(g2);
    let rg3 = plane_sum(g3);
    let ru0 = plane_sum(u0);
    let ru1 = plane_sum(u1);
    let ru2 = plane_sum(u2);
    let ru3 = plane_sum(u3);
    if comptime!(fuse_fwht) {
        if UNIT_POS_PLANE == 0u32 {
            let p4 = plane_in_cube * 4usize;
            if row0 < d_ff_u {
                sh_fwht[p4] = moe_act_val(rg0, ru0, alpha, limit, act_kind);
                sh_fwht[p4 + 1usize] = select(
                    row0 + 1usize < d_ff_u,
                    moe_act_val(rg1, ru1, alpha, limit, act_kind),
                    0.0f32,
                );
                sh_fwht[p4 + 2usize] = select(
                    row0 + 2usize < d_ff_u,
                    moe_act_val(rg2, ru2, alpha, limit, act_kind),
                    0.0f32,
                );
                sh_fwht[p4 + 3usize] = select(
                    row0 + 3usize < d_ff_u,
                    moe_act_val(rg3, ru3, alpha, limit, act_kind),
                    0.0f32,
                );
            } else {
                sh_fwht[p4] = 0.0f32;
                sh_fwht[p4 + 1usize] = 0.0f32;
                sh_fwht[p4 + 2usize] = 0.0f32;
                sh_fwht[p4 + 3usize] = 0.0f32;
            }
        }
        sync_cube();
        let tid = UNIT_POS_X as usize;
        let out_row = (CUBE_POS_X as usize) * 32usize + tid;
        if tid < 32usize && out_row < d_ff_u {
            let lane32 = UNIT_POS_X;
            let mut v = sh_fwht[tid];
            let p1 = plane_shuffle_xor(v, 1u32);
            v = select((lane32 & 1u32) != 0u32, p1 - v, v + p1);
            let p2 = plane_shuffle_xor(v, 2u32);
            v = select((lane32 & 2u32) != 0u32, p2 - v, v + p2);
            let p4 = plane_shuffle_xor(v, 4u32);
            v = select((lane32 & 4u32) != 0u32, p4 - v, v + p4);
            let p8 = plane_shuffle_xor(v, 8u32);
            v = select((lane32 & 8u32) != 0u32, p8 - v, v + p8);
            let p16 = plane_shuffle_xor(v, 16u32);
            v = select((lane32 & 16u32) != 0u32, p16 - v, v + p16);
            act_out[slot * d_ff_u + out_row] = v * 0.176_776_7_f32;
        }
    } else if UNIT_POS_PLANE == 0u32 && row0 < d_ff_u {
        act_out[slot * d_ff_u + row0] = moe_act_val(rg0, ru0, alpha, limit, act_kind);
        if row0 + 1usize < d_ff_u {
            act_out[slot * d_ff_u + row0 + 1usize] = moe_act_val(rg1, ru1, alpha, limit, act_kind);
        }
        if row0 + 2usize < d_ff_u {
            act_out[slot * d_ff_u + row0 + 2usize] = moe_act_val(rg2, ru2, alpha, limit, act_kind);
        }
        if row0 + 3usize < d_ff_u {
            act_out[slot * d_ff_u + row0 + 3usize] = moe_act_val(rg3, ru3, alpha, limit, act_kind);
        }
    }
}

/// Stage-2 weighted MoE down-projection for `U2_I8` (`is_u3 = false`) and `U3_SLICED` (`is_u3 = true`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_stage2_v3_rowquad_kernel(
    down_b2: &[Vector<u32, Const<4>>],
    down_b1: &[Vector<u32, Const<4>>],
    down_sc: &[u32],
    act_rot: &[Vector<f32, Const<4>>],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    dn_b2_stride: u32,
    dn_b1_stride: u32,
    dn_sc_stride: u32,
    #[comptime] has_shared: bool,
    #[comptime] is_u3: bool,
) {
    let n_planes = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let rq = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let tok = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let h_u = h as usize;
    let d_ff_u = d_ff as usize;
    let k_u = k_used as usize;
    let bpr = d_ff_u / 32usize;
    let row0 = rq * 4usize;

    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;
    let mut total2 = 0.0f32;
    let mut total3 = 0.0f32;

    if row0 < h_u {
        for s_idx in 0..k_u {
            let slot = tok * k_u + s_idx;
            let w_tok = top_w[slot];
            if w_tok != 0.0f32 {
                let exp = top_idx[slot] as usize;
                let db2_off = exp * (dn_b2_stride as usize);
                let db1_off = exp * (dn_b1_stride as usize);
                let dsc_off = exp * (dn_sc_stride as usize);
                let a_vec4_base = slot * (d_ff_u / 4usize);

                let mut acc0 = 0.0f32;
                let mut acc1 = 0.0f32;
                let mut acc2 = 0.0f32;
                let mut acc3 = 0.0f32;

                let mut b_idx = lane;
                while b_idx < bpr {
                    let sp = down_sc[dsc_off + rq * bpr + b_idx];
                    let s0 = unpack_ue5m3(sp);
                    let s1 = unpack_ue5m3(sp >> 8u32);
                    let s2 = unpack_ue5m3(sp >> 16u32);
                    let s3 = unpack_ue5m3(sp >> 24u32);

                    let mut b1_v = Vector::new(0u32);
                    if comptime!(is_u3) {
                        b1_v = down_b1[db1_off + rq * bpr + b_idx];
                    }

                    let mut d0 = 0.0f32;
                    let mut d1 = 0.0f32;
                    let mut d2 = 0.0f32;
                    let mut d3 = 0.0f32;
                    let mut sum_a = 0.0f32;

                    #[unroll]
                    for half in 0..2usize {
                        let b2_v = down_b2[db2_off + (rq * bpr + b_idx) * 2usize + half];
                        #[unroll]
                        for q in 0..4usize {
                            let av = act_rot[a_vec4_base + b_idx * 8usize + half * 4usize + q];
                            let af0 = av.extract(0usize);
                            let af1 = av.extract(1usize);
                            let af2 = av.extract(2usize);
                            let af3 = av.extract(3usize);
                            sum_a += af0 + af1 + af2 + af3;
                            let sh2 = (q * 8usize) as u32;
                            let sh1 = (half * 16usize + q * 4usize) as u32;

                            #[unroll]
                            for r in 0..4usize {
                                let w2 = v3_moe_vec4_lane(b2_v, r) >> sh2;
                                let mut q0 = w2 & 3u32;
                                let mut q1 = (w2 >> 2u32) & 3u32;
                                let mut q2 = (w2 >> 4u32) & 3u32;
                                let mut q3 = (w2 >> 6u32) & 3u32;
                                if comptime!(is_u3) {
                                    let w1 = v3_moe_vec4_lane(b1_v, r) >> sh1;
                                    q0 = (q0 << 1u32) | (w1 & 1u32);
                                    q1 = (q1 << 1u32) | ((w1 >> 1u32) & 1u32);
                                    q2 = (q2 << 1u32) | ((w1 >> 2u32) & 1u32);
                                    q3 = (q3 << 1u32) | ((w1 >> 3u32) & 1u32);
                                }
                                let dot = fma(
                                    crate::uma_quant_v3_kernels::u32_to_f32_magic(q3),
                                    af3,
                                    fma(
                                        crate::uma_quant_v3_kernels::u32_to_f32_magic(q2),
                                        af2,
                                        fma(
                                            crate::uma_quant_v3_kernels::u32_to_f32_magic(q1),
                                            af1,
                                            crate::uma_quant_v3_kernels::u32_to_f32_magic(q0) * af0,
                                        ),
                                    ),
                                );
                                if r == 0usize {
                                    d0 += dot;
                                } else if r == 1usize {
                                    d1 += dot;
                                } else if r == 2usize {
                                    d2 += dot;
                                } else {
                                    d3 += dot;
                                }
                            }
                        }
                    }
                    let mut bias = 1.5f32 * sum_a;
                    if comptime!(is_u3) {
                        bias = 3.5f32 * sum_a;
                    }
                    acc0 = fma(s0, d0 - bias, acc0);
                    acc1 = fma(s1, d1 - bias, acc1);
                    acc2 = fma(s2, d2 - bias, acc2);
                    acc3 = fma(s3, d3 - bias, acc3);
                    b_idx += stride;
                }

                total0 = fma(w_tok, acc0, total0);
                total1 = fma(w_tok, acc1, total1);
                total2 = fma(w_tok, acc2, total2);
                total3 = fma(w_tok, acc3, total3);
            }
        }
    }

    let r0 = plane_sum(total0);
    let r1 = plane_sum(total1);
    let r2 = plane_sum(total2);
    let r3 = plane_sum(total3);
    if UNIT_POS_PLANE == 0u32 && row0 < h_u {
        let base = tok * h_u + row0;
        let mut v0 = r0;
        if comptime!(has_shared) {
            v0 += shared_out[base];
        }
        out[base] = v0;
        if row0 + 1usize < h_u {
            let mut v1 = r1;
            if comptime!(has_shared) {
                v1 += shared_out[base + 1usize];
            }
            out[base + 1usize] = v1;
        }
        if row0 + 2usize < h_u {
            let mut v2 = r2;
            if comptime!(has_shared) {
                v2 += shared_out[base + 2usize];
            }
            out[base + 2usize] = v2;
        }
        if row0 + 3usize < h_u {
            let mut v3 = r3;
            if comptime!(has_shared) {
                v3 += shared_out[base + 3usize];
            }
            out[base + 3usize] = v3;
        }
    }
}

/// Stage-1 Row-Quad `U3_SLICED` (`3.25 bpw`) GPU MoE gate+up+activation kernel with optional
/// in-register `FWHT_32` fusion into `act_rot_scratch`.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u3_sliced_act(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_scratch: &GpuBuffer,
    act_rot_scratch: Option<&GpuBuffer>,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && x_rot.len.is_multiple_of(4)
            && gate_b2.len.is_multiple_of(4)
            && gate_b1.len.is_multiple_of(4)
            && up_b2.len.is_multiple_of(4)
            && up_b1.len.is_multiple_of(4),
        "moe_stage1_u3_sliced requires h%32==0, d_ff%32==0, and vec4 alignment"
    );
    let pdim = dev.profile.plane_dim.clamp(32, 64);
    let can_fuse = act_rot_scratch.is_some()
        && dev.has_fixed_plane_dim(32)
        && pdim == 32
        && dev.cube_dim_1d(256) >= 256
        && d_ff.is_multiple_of(32);
    let cube_dim = if can_fuse {
        256
    } else {
        dev.cube_dim_1d(256).max(pdim)
    };
    let planes_per_cube = (cube_dim / pdim).max(1);
    let cubes_x = if can_fuse {
        d_ff.div_ceil(32) as u32
    } else {
        (d_ff.div_ceil(4) as u32).div_ceil(planes_per_cube).max(1)
    };
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let gu_b1_stride = gu_sc_stride;
    let gu_b2_stride = gu_sc_stride * 2;
    let out_buf = if can_fuse {
        act_rot_scratch.expect("checked is_some")
    } else {
        act_scratch
    };
    unsafe {
        moe_stage1_v3_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, (batch * k_used) as u32, 1),
            CubeDim::new_1d(cube_dim),
            gate_b2.as_vec4_arg(),
            gate_b1.as_vec4_arg(),
            gate_sc.as_arg(),
            up_b2.as_vec4_arg(),
            up_b1.as_vec4_arg(),
            up_sc.as_arg(),
            x_rot.as_vec4_arg(),
            top_idx.as_arg(),
            out_buf.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            gu_b2_stride as u32,
            gu_b1_stride as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            act_kind,
            true,
            can_fuse,
        );
    }
    dev.record_launch();
    if let Some(rot) = act_rot_scratch
        && !can_fuse
    {
        crate::uma_quant_kernels::fwht_rows_block32(dev, act_scratch, rot, batch * k_used * d_ff);
    }
}

/// Stage-1 Row-Quad `U3_SLICED` (`3.25 bpw`) GPU MoE gate+up+activation kernel.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u3_sliced(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_scratch: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
) {
    moe_stage1_u3_sliced_act(
        dev,
        gate_b2,
        gate_b1,
        gate_sc,
        up_b2,
        up_b1,
        up_sc,
        x_rot,
        top_idx,
        act_scratch,
        None,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        act_kind,
    );
}

/// Stage-2 Row-Quad `U3_SLICED` (`3.25 bpw`) GPU MoE weighted down-projection.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_u3_sliced(
    dev: &UmaDevice,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && act_rot_scratch.len.is_multiple_of(4)
            && down_b2.len.is_multiple_of(4)
            && down_b1.len.is_multiple_of(4),
        "moe_stage2_u3_sliced requires h%32==0, d_ff%32==0, and vec4 alignment"
    );
    let pdim = dev.profile.plane_dim.clamp(32, 64);
    let cube_dim = dev.cube_dim_1d(256).max(pdim);
    let planes_per_cube = (cube_dim / pdim).max(1);
    let cubes_x = (h.div_ceil(4) as u32).div_ceil(planes_per_cube).max(1);
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let dn_b1_stride = dn_sc_stride;
    let dn_b2_stride = dn_sc_stride * 2;
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    unsafe {
        moe_stage2_v3_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, batch as u32, 1),
            CubeDim::new_1d(cube_dim),
            down_b2.as_vec4_arg(),
            down_b1.as_vec4_arg(),
            down_sc.as_arg(),
            act_rot_scratch.as_vec4_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_b2_stride as u32,
            dn_b1_stride as u32,
            dn_sc_stride as u32,
            has_shared,
            true,
        );
    }
    dev.record_launch();
}

/// Stage-1 Row-Quad `U2_I8` (`2.25 bpw`) GPU MoE gate+up+activation kernel with optional
/// in-register `FWHT_32` fusion into `act_rot_scratch`.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u2_i8_act(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_scratch: &GpuBuffer,
    act_rot_scratch: Option<&GpuBuffer>,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && x_rot.len.is_multiple_of(4)
            && gate_b2.len.is_multiple_of(4)
            && up_b2.len.is_multiple_of(4),
        "moe_stage1_u2_i8 requires h%32==0, d_ff%32==0, and vec4 alignment"
    );
    let pdim = dev.profile.plane_dim.clamp(32, 64);
    let can_fuse = act_rot_scratch.is_some()
        && dev.has_fixed_plane_dim(32)
        && pdim == 32
        && dev.cube_dim_1d(256) >= 256
        && d_ff.is_multiple_of(32);
    let cube_dim = if can_fuse {
        256
    } else {
        dev.cube_dim_1d(256).max(pdim)
    };
    let planes_per_cube = (cube_dim / pdim).max(1);
    let cubes_x = if can_fuse {
        d_ff.div_ceil(32) as u32
    } else {
        (d_ff.div_ceil(4) as u32).div_ceil(planes_per_cube).max(1)
    };
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let gu_b2_stride = gu_sc_stride * 2;
    let out_buf = if can_fuse {
        act_rot_scratch.expect("checked is_some")
    } else {
        act_scratch
    };
    unsafe {
        moe_stage1_v3_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, (batch * k_used) as u32, 1),
            CubeDim::new_1d(cube_dim),
            gate_b2.as_vec4_arg(),
            gate_b2.as_vec4_arg(),
            gate_sc.as_arg(),
            up_b2.as_vec4_arg(),
            up_b2.as_vec4_arg(),
            up_sc.as_arg(),
            x_rot.as_vec4_arg(),
            top_idx.as_arg(),
            out_buf.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            gu_b2_stride as u32,
            0u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            act_kind,
            false,
            can_fuse,
        );
    }
    dev.record_launch();
    if let Some(rot) = act_rot_scratch
        && !can_fuse
    {
        crate::uma_quant_kernels::fwht_rows_block32(dev, act_scratch, rot, batch * k_used * d_ff);
    }
}

/// Stage-1 Row-Quad `U2_I8` (`2.25 bpw`) GPU MoE gate+up+activation kernel.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_u2_i8(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_scratch: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
) {
    moe_stage1_u2_i8_act(
        dev,
        gate_b2,
        gate_sc,
        up_b2,
        up_sc,
        x_rot,
        top_idx,
        act_scratch,
        None,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        act_kind,
    );
}

/// Stage-2 Row-Quad `U2_I8` (`2.25 bpw`) GPU MoE weighted down-projection.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_u2_i8(
    dev: &UmaDevice,
    down_b2: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && act_rot_scratch.len.is_multiple_of(4)
            && down_b2.len.is_multiple_of(4),
        "moe_stage2_u2_i8 requires h%32==0, d_ff%32==0, and vec4 alignment"
    );
    let pdim = dev.profile.plane_dim.clamp(32, 64);
    let cube_dim = dev.cube_dim_1d(256).max(pdim);
    let planes_per_cube = (cube_dim / pdim).max(1);
    let cubes_x = (h.div_ceil(4) as u32).div_ceil(planes_per_cube).max(1);
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let dn_b2_stride = dn_sc_stride * 2;
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    unsafe {
        moe_stage2_v3_rowquad_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, batch as u32, 1),
            CubeDim::new_1d(cube_dim),
            down_b2.as_vec4_arg(),
            down_b2.as_vec4_arg(),
            down_sc.as_arg(),
            act_rot_scratch.as_vec4_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_b2_stride as u32,
            0u32,
            dn_sc_stride as u32,
            has_shared,
            false,
        );
    }
    dev.record_launch();
}

/// Zero-drain GPU MoE forward for `U3_SLICED` (`3.25 bpw`) 3D Row-Quad packed experts.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_u3_sliced(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_scratch: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    moe_stage1_u3_sliced_act(
        dev,
        gate_b2,
        gate_b1,
        gate_sc,
        up_b2,
        up_b1,
        up_sc,
        x_rot,
        top_idx,
        act_scratch,
        Some(act_rot_scratch),
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        if use_oai { 1 } else { 0 },
    );
    moe_stage2_u3_sliced(
        dev,
        down_b2,
        down_b1,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        out,
        batch,
        h,
        d_ff,
        k_used,
    );
}

/// Zero-drain GPU MoE forward for `U2_I8` (`2.25 bpw`) 3D Row-Quad packed experts.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_u2_i8(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_scratch: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    moe_stage1_u2_i8_act(
        dev,
        gate_b2,
        gate_sc,
        up_b2,
        up_sc,
        x_rot,
        top_idx,
        act_scratch,
        Some(act_rot_scratch),
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        if use_oai { 1 } else { 0 },
    );
    moe_stage2_u2_i8(
        dev,
        down_b2,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        out,
        batch,
        h,
        d_ff,
        k_used,
    );
}

/// Unclamped bucket-sorted GGML raw MoE prefill forward with optional fused shared-expert residual add.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_ggml_raw_grouped(
    dev: &UmaDevice,
    gate_raw: &GpuBuffer,
    gate_dtype: DType,
    up_raw: &GpuBuffer,
    up_dtype: DType,
    down_raw: &GpuBuffer,
    down_dtype: DType,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_act: &GpuBuffer,
    grouped_out: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    moe_forward_ggml_raw_grouped_impl(
        dev,
        gate_raw,
        gate_dtype,
        up_raw,
        up_dtype,
        down_raw,
        down_dtype,
        x,
        top_idx,
        top_w,
        expert_offsets,
        sorted_tok,
        sorted_w,
        slot_to_sorted,
        grouped_act,
        grouped_out,
        shared_out,
        out,
        batch,
        n_experts,
        h,
        d_ff,
        k_used,
        0.0,
    );
}

// ============================================================================
// High-Occupancy Wave32/64 DP4A + Q8_1_BlockSum MoE Kernels (U_PROG24 / U3_SLICED / U2_I8)
// ============================================================================

/// Shared epilogue for `CubeDim = 128..=256` Stage-1 MoE kernels: transforms `sh_fwht[0..32]`
/// via in-register FWHT-32 + `Q8_1_BlockSum` into `(act_q8_qs, act_q8_scales, act_q8_sums)`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn moe_sh_fwht32_to_q8_1_blocksum(
    sh_fwht: &mut Shared<[f32]>,
    sh_aux: &mut Shared<[f32]>,
    tid: usize,
    out_blk: usize,
    act_q8_qs: &mut [u32],
    act_q8_scales: &mut [f32],
    act_q8_sums: &mut [u32],
) {
    sync_cube();
    if PLANE_DIM >= 32u32 {
        if PLANE_POS == 0u32 {
            let lane = UNIT_POS_PLANE as usize;
            let active = lane < 32usize;
            let mut v = select(active, sh_fwht[select(active, lane, 0usize)], 0.0f32);
            let p1 = plane_shuffle_xor(v, 1u32);
            v = select((lane & 1usize) != 0usize, p1 - v, v + p1);
            let p2 = plane_shuffle_xor(v, 2u32);
            v = select((lane & 2usize) != 0usize, p2 - v, v + p2);
            let p4 = plane_shuffle_xor(v, 4u32);
            v = select((lane & 4usize) != 0usize, p4 - v, v + p4);
            let p8 = plane_shuffle_xor(v, 8u32);
            v = select((lane & 8usize) != 0usize, p8 - v, v + p8);
            let p16 = plane_shuffle_xor(v, 16u32);
            v = select((lane & 16usize) != 0usize, p16 - v, v + p16);
            v *= 0.176_776_7_f32;
            crate::hyperconn::quantize_subblock32_q8_1_inner(
                v,
                active,
                lane,
                out_blk,
                0usize,
                1usize,
                act_q8_qs,
                act_q8_scales,
                act_q8_sums,
                true,
            );
        }
    } else {
        if tid < 32usize {
            let mut v = sh_fwht[tid];
            let p1 = plane_shuffle_xor(v, 1u32);
            v = select((tid & 1usize) != 0usize, p1 - v, v + p1);
            let p2 = plane_shuffle_xor(v, 2u32);
            v = select((tid & 2usize) != 0usize, p2 - v, v + p2);
            let p4 = plane_shuffle_xor(v, 4u32);
            v = select((tid & 4usize) != 0usize, p4 - v, v + p4);
            let p8 = plane_shuffle_xor(v, 8u32);
            v = select((tid & 8usize) != 0usize, p8 - v, v + p8);
            sh_fwht[tid] = v;
        }
        sync_cube();
        let res = if tid < 32usize {
            let v_self = sh_fwht[tid];
            let v_peer = sh_fwht[tid ^ 16usize];
            select((tid & 16usize) != 0usize, v_peer - v_self, v_self + v_peer) * 0.176_776_7_f32
        } else {
            0.0f32
        };
        let mut amax = f32::abs(res);
        amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
        let wave = tid / 16usize;
        let lane = tid % 16usize;
        if lane == 0usize && wave < 2usize {
            sh_aux[wave] = amax;
        }
        sync_cube();
        let bmax = f32::max(sh_aux[0usize], sh_aux[1usize]);
        let d = bmax / 127.0f32;
        let inv_d = select(bmax > 0.0f32, 127.0f32 / bmax, 0.0f32);
        let q = i32::cast_from(f32::clamp(f32::round(res * inv_d), -127.0f32, 127.0f32));
        let mut q_sum = select(tid < 32usize, q, 0i32);
        q_sum += plane_shuffle_xor(q_sum, 1u32);
        q_sum += plane_shuffle_xor(q_sum, 2u32);
        q_sum += plane_shuffle_xor(q_sum, 4u32);
        q_sum += plane_shuffle_xor(q_sum, 8u32);
        if lane == 0usize && wave < 2usize {
            sh_fwht[wave] = f32::cast_from(q_sum);
        }
        sync_cube();
        if tid < 32usize {
            let b0 = u32::reinterpret(q) & 0xFFu32;
            let b1 = plane_shuffle_xor(b0, 1u32);
            let pair = b0 | (b1 << 8u32);
            let pair_hi = plane_shuffle_xor(pair, 2u32);
            if tid == 0usize {
                act_q8_scales[out_blk] = d;
                act_q8_sums[out_blk] =
                    u32::reinterpret(i32::cast_from(sh_fwht[0usize] + sh_fwht[1usize]));
            }
            if (tid % 4usize) == 0usize {
                act_q8_qs[out_blk * 8usize + tid / 4usize] = pair | (pair_hi << 16u32);
            }
        }
    }
}

/// Low-VGPR Row-Quad `dp4a + Q8_1_BlockSum` Stage-1 kernel for `U3_SLICED` (`has_b1=true`) and `U2_I8` (`has_b1=false`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_gate_up_swiglu_v3_rq_dp4a_blocksum_kernel(
    gate_b2: &[Vector<u32, Const<4>>],
    gate_b1: &[Vector<u32, Const<4>>],
    gate_sc: &[u32],
    up_b2: &[Vector<u32, Const<4>>],
    up_b1: &[Vector<u32, Const<4>>],
    up_sc: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    x_q8_sums: &[i32],
    top_idx: &[u32],
    act_q8_qs: &mut [u32],
    act_q8_scales: &mut [f32],
    act_q8_sums: &mut [u32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    gu_b2_stride: u32,
    gu_b1_stride: u32,
    gu_sc_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] has_b1: bool,
    #[comptime] act_type: u32,
) {
    let blk_x = CUBE_POS_X as usize;
    let tk = CUBE_POS_Y as usize;
    let ku = k_used as usize;
    let t = tk / ku;
    let exp = top_idx[tk] as usize;
    let tid = UNIT_POS_X as usize;
    let wave = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let stride = PLANE_DIM as usize;

    let dff_u = d_ff as usize;
    let bpr = (h as usize) / 32usize;
    let gb2_off = exp * (gu_b2_stride as usize);
    let gb1_off = exp * (gu_b1_stride as usize);
    let gsc_off = exp * (gu_sc_stride as usize);
    let x_qs_off = t * bpr * 2usize;
    let x_sc_off = t * bpr;

    let mut sh_fwht = Shared::<[f32]>::new_slice(32usize);
    let mut sh_aux = Shared::<[f32]>::new_slice(4usize);

    let mut rq_rel = wave;
    while rq_rel < 8usize {
        let row0 = blk_x * 32usize + rq_rel * 4usize;
        let rq = blk_x * 8usize + rq_rel;
        let mut g0 = 0.0f32;
        let mut g1 = 0.0f32;
        let mut g2 = 0.0f32;
        let mut g3 = 0.0f32;
        let mut u0 = 0.0f32;
        let mut u1 = 0.0f32;
        let mut u2 = 0.0f32;
        let mut u3 = 0.0f32;

        if row0 < dff_u {
            let mut b_idx = lane;
            while b_idx < bpr {
                let blk_off = rq * bpr + b_idx;
                let xd = x_q8_scales[x_sc_off + b_idx];
                let x_sum_f = f32::cast_from(x_q8_sums[x_sc_off + b_idx]);

                // Gate pass
                {
                    let mut d0 = 0i32;
                    let mut d1 = 0i32;
                    let mut d2 = 0i32;
                    let mut d3 = 0i32;
                    #[unroll]
                    for half in 0..2usize {
                        let v2 = gate_b2[gb2_off + blk_off * 2usize + half];
                        let w0 = v2.extract(0usize);
                        let w1 = v2.extract(1usize);
                        let w2 = v2.extract(2usize);
                        let w3 = v2.extract(3usize);
                        let xv = x_q8_qs[x_qs_off + b_idx * 2usize + half];
                        #[unroll]
                        for k4 in 0..4usize {
                            let xw = i32::reinterpret(xv.extract(k4));
                            let sh2 = (k4 * 8usize) as u32;
                            d0 = dp4a(i32::reinterpret(spread_2bit_x4(w0 >> sh2)), xw, d0);
                            d1 = dp4a(i32::reinterpret(spread_2bit_x4(w1 >> sh2)), xw, d1);
                            d2 = dp4a(i32::reinterpret(spread_2bit_x4(w2 >> sh2)), xw, d2);
                            d3 = dp4a(i32::reinterpret(spread_2bit_x4(w3 >> sh2)), xw, d3);
                        }
                    }
                    if comptime!(has_b1) {
                        let mut l0 = 0i32;
                        let mut l1 = 0i32;
                        let mut l2 = 0i32;
                        let mut l3 = 0i32;
                        let v1 = gate_b1[gb1_off + blk_off];
                        let m0 = v1.extract(0usize);
                        let m1 = v1.extract(1usize);
                        let m2 = v1.extract(2usize);
                        let m3 = v1.extract(3usize);
                        #[unroll]
                        for half in 0..2usize {
                            let xv = x_q8_qs[x_qs_off + b_idx * 2usize + half];
                            let hb = half * 16usize;
                            #[unroll]
                            for k4 in 0..4usize {
                                let xw = i32::reinterpret(xv.extract(k4));
                                let sh1 = (hb + k4 * 4usize) as u32;
                                l0 = dp4a(i32::reinterpret(spread_1bit_x4(m0 >> sh1)), xw, l0);
                                l1 = dp4a(i32::reinterpret(spread_1bit_x4(m1 >> sh1)), xw, l1);
                                l2 = dp4a(i32::reinterpret(spread_1bit_x4(m2 >> sh1)), xw, l2);
                                l3 = dp4a(i32::reinterpret(spread_1bit_x4(m3 >> sh1)), xw, l3);
                            }
                        }
                        d0 = (d0 << 1i32) + l0;
                        d1 = (d1 << 1i32) + l1;
                        d2 = (d2 << 1i32) + l2;
                        d3 = (d3 << 1i32) + l3;
                    }
                    let sp = gate_sc[gsc_off + blk_off];
                    let x_bias = if comptime!(has_b1) { 3.5f32 } else { 1.5f32 } * x_sum_f;
                    g0 = fma(unpack_ue5m3(sp) * xd, f32::cast_from(d0) - x_bias, g0);
                    g1 = fma(
                        unpack_ue5m3(sp >> 8u32) * xd,
                        f32::cast_from(d1) - x_bias,
                        g1,
                    );
                    g2 = fma(
                        unpack_ue5m3(sp >> 16u32) * xd,
                        f32::cast_from(d2) - x_bias,
                        g2,
                    );
                    g3 = fma(
                        unpack_ue5m3(sp >> 24u32) * xd,
                        f32::cast_from(d3) - x_bias,
                        g3,
                    );
                }

                // Up pass
                {
                    let mut d0 = 0i32;
                    let mut d1 = 0i32;
                    let mut d2 = 0i32;
                    let mut d3 = 0i32;
                    #[unroll]
                    for half in 0..2usize {
                        let v2 = up_b2[gb2_off + blk_off * 2usize + half];
                        let w0 = v2.extract(0usize);
                        let w1 = v2.extract(1usize);
                        let w2 = v2.extract(2usize);
                        let w3 = v2.extract(3usize);
                        let xv = x_q8_qs[x_qs_off + b_idx * 2usize + half];
                        #[unroll]
                        for k4 in 0..4usize {
                            let xw = i32::reinterpret(xv.extract(k4));
                            let sh2 = (k4 * 8usize) as u32;
                            d0 = dp4a(i32::reinterpret(spread_2bit_x4(w0 >> sh2)), xw, d0);
                            d1 = dp4a(i32::reinterpret(spread_2bit_x4(w1 >> sh2)), xw, d1);
                            d2 = dp4a(i32::reinterpret(spread_2bit_x4(w2 >> sh2)), xw, d2);
                            d3 = dp4a(i32::reinterpret(spread_2bit_x4(w3 >> sh2)), xw, d3);
                        }
                    }
                    if comptime!(has_b1) {
                        let mut l0 = 0i32;
                        let mut l1 = 0i32;
                        let mut l2 = 0i32;
                        let mut l3 = 0i32;
                        let v1 = up_b1[gb1_off + blk_off];
                        let m0 = v1.extract(0usize);
                        let m1 = v1.extract(1usize);
                        let m2 = v1.extract(2usize);
                        let m3 = v1.extract(3usize);
                        #[unroll]
                        for half in 0..2usize {
                            let xv = x_q8_qs[x_qs_off + b_idx * 2usize + half];
                            let hb = half * 16usize;
                            #[unroll]
                            for k4 in 0..4usize {
                                let xw = i32::reinterpret(xv.extract(k4));
                                let sh1 = (hb + k4 * 4usize) as u32;
                                l0 = dp4a(i32::reinterpret(spread_1bit_x4(m0 >> sh1)), xw, l0);
                                l1 = dp4a(i32::reinterpret(spread_1bit_x4(m1 >> sh1)), xw, l1);
                                l2 = dp4a(i32::reinterpret(spread_1bit_x4(m2 >> sh1)), xw, l2);
                                l3 = dp4a(i32::reinterpret(spread_1bit_x4(m3 >> sh1)), xw, l3);
                            }
                        }
                        d0 = (d0 << 1i32) + l0;
                        d1 = (d1 << 1i32) + l1;
                        d2 = (d2 << 1i32) + l2;
                        d3 = (d3 << 1i32) + l3;
                    }
                    let sp = up_sc[gsc_off + blk_off];
                    let x_bias = if comptime!(has_b1) { 3.5f32 } else { 1.5f32 } * x_sum_f;
                    u0 = fma(unpack_ue5m3(sp) * xd, f32::cast_from(d0) - x_bias, u0);
                    u1 = fma(
                        unpack_ue5m3(sp >> 8u32) * xd,
                        f32::cast_from(d1) - x_bias,
                        u1,
                    );
                    u2 = fma(
                        unpack_ue5m3(sp >> 16u32) * xd,
                        f32::cast_from(d2) - x_bias,
                        u2,
                    );
                    u3 = fma(
                        unpack_ue5m3(sp >> 24u32) * xd,
                        f32::cast_from(d3) - x_bias,
                        u3,
                    );
                }

                b_idx += stride;
            }
        }

        let sg0 = plane_sum(g0);
        let sg1 = plane_sum(g1);
        let sg2 = plane_sum(g2);
        let sg3 = plane_sum(g3);
        let su0 = plane_sum(u0);
        let su1 = plane_sum(u1);
        let su2 = plane_sum(u2);
        let su3 = plane_sum(u3);
        if lane == 0usize {
            let f_base = rq_rel * 4usize;
            sh_fwht[f_base] = select(
                row0 < dff_u,
                moe_act_val(sg0, su0, alpha, limit, act_type),
                0.0f32,
            );
            sh_fwht[f_base + 1usize] = select(
                row0 + 1usize < dff_u,
                moe_act_val(sg1, su1, alpha, limit, act_type),
                0.0f32,
            );
            sh_fwht[f_base + 2usize] = select(
                row0 + 2usize < dff_u,
                moe_act_val(sg2, su2, alpha, limit, act_type),
                0.0f32,
            );
            sh_fwht[f_base + 3usize] = select(
                row0 + 3usize < dff_u,
                moe_act_val(sg3, su3, alpha, limit, act_type),
                0.0f32,
            );
        }
        rq_rel += n_planes;
    }

    let out_blk = tk * (dff_u / 32usize) + blk_x;
    moe_sh_fwht32_to_q8_1_blocksum(
        &mut sh_fwht,
        &mut sh_aux,
        tid,
        out_blk,
        act_q8_qs,
        act_q8_scales,
        act_q8_sums,
    );
}

/// Low-VGPR Row-Pair `dp4a + Q8_1_BlockSum` Stage-2 kernel for `U3_SLICED` (`has_b1=true`) and `U2_I8` (`has_b1=false`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_down_v3_rp_dp4a_blocksum_kernel(
    down_b2: &[Vector<u32, Const<2>>],
    down_b1: &[Vector<u32, Const<2>>],
    down_sc: &[u32],
    act_q8_qs: &[Vector<u32, Const<4>>],
    act_q8_scales: &[f32],
    act_q8_sums: &[i32],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    shared_gate: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    dn_b2_v2_stride: u32,
    dn_b1_v2_stride: u32,
    dn_sc_stride: u32,
    #[comptime] has_b1: bool,
    #[comptime] has_shared: bool,
    #[comptime] has_shared_gate: bool,
) {
    let rp = (CUBE_POS_X * (CUBE_DIM_X / PLANE_DIM) + PLANE_POS) as usize;
    let t = CUBE_POS_Z as usize;
    let ku = k_used as usize;
    let h_u = h as usize;
    let bpr = (d_ff as usize) / 32usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rq = rp / 2usize;
    let sub = rp % 2usize;
    let row0 = rp * 2usize;

    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;

    if row0 < h_u {
        let s_sh = (sub * 16usize) as u32;
        let total_blocks = ku * bpr;
        let mut idx = lane;
        while idx < total_blocks {
            let slot = idx / bpr;
            let b_idx = idx - slot * bpr;
            let tk = t * ku + slot;
            let tw = top_w[tk];
            if tw != 0.0f32 {
                let exp = top_idx[tk] as usize;
                let db2_off = exp * (dn_b2_v2_stride as usize);
                let db1_off = exp * (dn_b1_v2_stride as usize);
                let dsc_off = exp * (dn_sc_stride as usize);
                let act_qs_off = tk * bpr * 2usize;
                let act_sc_off = tk * bpr;

                let blk_off = rq * bpr + b_idx;
                let mut dot_hi0 = 0i32;
                let mut dot_hi1 = 0i32;
                #[unroll]
                for half in 0..2usize {
                    let v2 = down_b2[db2_off + (blk_off * 2usize + half) * 2usize + sub];
                    let w0 = v2.extract(0usize);
                    let w1 = v2.extract(1usize);
                    let xv = act_q8_qs[act_qs_off + b_idx * 2usize + half];
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh2 = (k4 * 8usize) as u32;
                        dot_hi0 = dp4a(i32::reinterpret(spread_2bit_x4(w0 >> sh2)), xw, dot_hi0);
                        dot_hi1 = dp4a(i32::reinterpret(spread_2bit_x4(w1 >> sh2)), xw, dot_hi1);
                    }
                }
                let (dot0, dot1) = if comptime!(has_b1) {
                    let mut dot_lo0 = 0i32;
                    let mut dot_lo1 = 0i32;
                    let v1 = down_b1[db1_off + blk_off * 2usize + sub];
                    let m0 = v1.extract(0usize);
                    let m1 = v1.extract(1usize);
                    #[unroll]
                    for half in 0..2usize {
                        let xv = act_q8_qs[act_qs_off + b_idx * 2usize + half];
                        let hb = half * 16usize;
                        #[unroll]
                        for k4 in 0..4usize {
                            let xw = i32::reinterpret(xv.extract(k4));
                            let sh1 = (hb + k4 * 4usize) as u32;
                            dot_lo0 =
                                dp4a(i32::reinterpret(spread_1bit_x4(m0 >> sh1)), xw, dot_lo0);
                            dot_lo1 =
                                dp4a(i32::reinterpret(spread_1bit_x4(m1 >> sh1)), xw, dot_lo1);
                        }
                    }
                    ((dot_hi0 << 1i32) + dot_lo0, (dot_hi1 << 1i32) + dot_lo1)
                } else {
                    (dot_hi0, dot_hi1)
                };
                let sp = down_sc[dsc_off + blk_off];
                let ws0 = tw * unpack_ue5m3(sp >> s_sh);
                let ws1 = tw * unpack_ue5m3(sp >> (s_sh + 8u32));
                let xd = act_q8_scales[act_sc_off + b_idx];
                let x_bias = if comptime!(has_b1) { 3.5f32 } else { 1.5f32 }
                    * f32::cast_from(act_q8_sums[act_sc_off + b_idx]);
                total0 = fma(ws0 * xd, f32::cast_from(dot0) - x_bias, total0);
                total1 = fma(ws1 * xd, f32::cast_from(dot1) - x_bias, total1);
            }
            idx += stride;
        }
    }

    let r0 = plane_sum(total0);
    let r1 = plane_sum(total1);
    if UNIT_POS_PLANE == 0u32 && row0 < h_u {
        let out_off = t * h_u + row0;
        let sg = if has_shared && has_shared_gate {
            1.0f32 / (1.0f32 + f32::exp(-shared_gate[t]))
        } else {
            f32::new(1.0f32)
        };
        out[out_off] = if has_shared {
            r0 + shared_out[out_off] * sg
        } else {
            r0
        };
        if row0 + 1usize < h_u {
            out[out_off + 1usize] = if has_shared {
                r1 + shared_out[out_off + 1usize] * sg
            } else {
                r1
            };
        }
    }
}

/// Wave32 Row-Pair `dp4a + Q8_1_BlockSum` Stage-1 kernel for `U_PROG24` MoE (zero `dp4a(ones, xw)`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_gate_up_swiglu_uprog24_blocksum_dp4a_kernel(
    gate_hi: &[Vector<u32, Const<2>>],
    gate_lo: &[Vector<u32, Const<2>>],
    gate_sc: &[u32],
    up_hi: &[Vector<u32, Const<2>>],
    up_lo: &[Vector<u32, Const<2>>],
    up_sc: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    x_q8_sums: &[i32],
    top_idx: &[u32],
    act_q8_qs: &mut [u32],
    act_q8_scales: &mut [f32],
    act_q8_sums: &mut [u32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    gu_bp_v2_stride: u32,
    gu_sc_stride: u32,
    alpha: f32,
    limit: f32,
    #[comptime] act_type: u32,
) {
    let blk_x = CUBE_POS_X as usize;
    let tk = CUBE_POS_Y as usize;
    let ku = k_used as usize;
    let t = tk / ku;
    let exp = top_idx[tk] as usize;
    let tid = UNIT_POS_X as usize;
    let wave = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let stride = PLANE_DIM as usize;

    let dff_u = d_ff as usize;
    let bpr = (h as usize) / 32usize;
    let gbp_off = exp * (gu_bp_v2_stride as usize);
    let gsc_off = exp * (gu_sc_stride as usize);
    let x_qs_off = t * bpr * 2usize;
    let x_sc_off = t * bpr;

    let mut sh_fwht = Shared::<[f32]>::new_slice(32usize);
    let mut sh_aux = Shared::<[f32]>::new_slice(4usize);

    let mut rq_rel = wave;
    while rq_rel < 8usize {
        let rq = blk_x * 8usize + rq_rel;
        let row0 = rq * 4usize;
        let r0 = if row0 < dff_u { row0 } else { 0usize };
        let r1 = if row0 + 1usize < dff_u {
            row0 + 1usize
        } else {
            r0
        };
        let r2 = if row0 + 2usize < dff_u {
            row0 + 2usize
        } else {
            r0
        };
        let r3 = if row0 + 3usize < dff_u {
            row0 + 3usize
        } else {
            r0
        };
        let mut g0 = 0.0f32;
        let mut g1 = 0.0f32;
        let mut g2 = 0.0f32;
        let mut g3 = 0.0f32;
        let mut u0 = 0.0f32;
        let mut u1 = 0.0f32;
        let mut u2 = 0.0f32;
        let mut u3 = 0.0f32;

        if row0 < dff_u {
            let mut b_idx = lane;
            while b_idx < bpr {
                let xd = x_q8_scales[x_sc_off + b_idx];
                let x_bias = 7.5f32 * f32::cast_from(x_q8_sums[x_sc_off + b_idx]);
                let gsp = gate_sc[gsc_off + rq * bpr + b_idx];
                let usp = up_sc[gsc_off + rq * bpr + b_idx];

                // Gate pair (r0, r1) & (r2, r3) with linearity-split hi/lo
                #[unroll]
                for sub_pair in 0..2usize {
                    let ra = if sub_pair == 0usize { r0 } else { r2 };
                    let rb = if sub_pair == 0usize { r1 } else { r3 };
                    let oa = gbp_off + ra * bpr + b_idx;
                    let ob = gbp_off + rb * bpr + b_idx;
                    let mut d_hi0 = 0i32;
                    let mut d_hi1 = 0i32;
                    let hwa = gate_hi[oa];
                    let hwb = gate_hi[ob];
                    #[unroll]
                    for half in 0..2usize {
                        let ha = hwa.extract(half);
                        let hb = hwb.extract(half);
                        let xv = x_q8_qs[x_qs_off + b_idx * 2usize + half];
                        #[unroll]
                        for k4 in 0..4usize {
                            let xw = i32::reinterpret(xv.extract(k4));
                            let sh = (k4 * 8usize) as u32;
                            d_hi0 = dp4a(i32::reinterpret(spread_2bit_x4(ha >> sh)), xw, d_hi0);
                            d_hi1 = dp4a(i32::reinterpret(spread_2bit_x4(hb >> sh)), xw, d_hi1);
                        }
                    }
                    let mut d_lo0 = 0i32;
                    let mut d_lo1 = 0i32;
                    let lwa = gate_lo[oa];
                    let lwb = gate_lo[ob];
                    #[unroll]
                    for half in 0..2usize {
                        let la = lwa.extract(half);
                        let lb = lwb.extract(half);
                        let xv = x_q8_qs[x_qs_off + b_idx * 2usize + half];
                        #[unroll]
                        for k4 in 0..4usize {
                            let xw = i32::reinterpret(xv.extract(k4));
                            let sh = (k4 * 8usize) as u32;
                            d_lo0 = dp4a(i32::reinterpret(spread_2bit_x4(la >> sh)), xw, d_lo0);
                            d_lo1 = dp4a(i32::reinterpret(spread_2bit_x4(lb >> sh)), xw, d_lo1);
                        }
                    }
                    let da = (d_hi0 << 2i32) + d_lo0;
                    let db = (d_hi1 << 2i32) + d_lo1;
                    let sh_s = (sub_pair * 16usize) as u32;
                    let sa = unpack_ue5m3(gsp >> sh_s);
                    let sb = unpack_ue5m3(gsp >> (sh_s + 8u32));
                    if sub_pair == 0usize {
                        g0 = fma(sa * xd, f32::cast_from(da) - x_bias, g0);
                        g1 = fma(sb * xd, f32::cast_from(db) - x_bias, g1);
                    } else {
                        g2 = fma(sa * xd, f32::cast_from(da) - x_bias, g2);
                        g3 = fma(sb * xd, f32::cast_from(db) - x_bias, g3);
                    }
                }

                // Up pair (r0, r1) & (r2, r3) with linearity-split hi/lo
                #[unroll]
                for sub_pair in 0..2usize {
                    let ra = if sub_pair == 0usize { r0 } else { r2 };
                    let rb = if sub_pair == 0usize { r1 } else { r3 };
                    let oa = gbp_off + ra * bpr + b_idx;
                    let ob = gbp_off + rb * bpr + b_idx;
                    let mut d_hi0 = 0i32;
                    let mut d_hi1 = 0i32;
                    let hwa = up_hi[oa];
                    let hwb = up_hi[ob];
                    #[unroll]
                    for half in 0..2usize {
                        let ha = hwa.extract(half);
                        let hb = hwb.extract(half);
                        let xv = x_q8_qs[x_qs_off + b_idx * 2usize + half];
                        #[unroll]
                        for k4 in 0..4usize {
                            let xw = i32::reinterpret(xv.extract(k4));
                            let sh = (k4 * 8usize) as u32;
                            d_hi0 = dp4a(i32::reinterpret(spread_2bit_x4(ha >> sh)), xw, d_hi0);
                            d_hi1 = dp4a(i32::reinterpret(spread_2bit_x4(hb >> sh)), xw, d_hi1);
                        }
                    }
                    let mut d_lo0 = 0i32;
                    let mut d_lo1 = 0i32;
                    let lwa = up_lo[oa];
                    let lwb = up_lo[ob];
                    #[unroll]
                    for half in 0..2usize {
                        let la = lwa.extract(half);
                        let lb = lwb.extract(half);
                        let xv = x_q8_qs[x_qs_off + b_idx * 2usize + half];
                        #[unroll]
                        for k4 in 0..4usize {
                            let xw = i32::reinterpret(xv.extract(k4));
                            let sh = (k4 * 8usize) as u32;
                            d_lo0 = dp4a(i32::reinterpret(spread_2bit_x4(la >> sh)), xw, d_lo0);
                            d_lo1 = dp4a(i32::reinterpret(spread_2bit_x4(lb >> sh)), xw, d_lo1);
                        }
                    }
                    let da = (d_hi0 << 2i32) + d_lo0;
                    let db = (d_hi1 << 2i32) + d_lo1;
                    let sh_s = (sub_pair * 16usize) as u32;
                    let sa = unpack_ue5m3(usp >> sh_s);
                    let sb = unpack_ue5m3(usp >> (sh_s + 8u32));
                    if sub_pair == 0usize {
                        u0 = fma(sa * xd, f32::cast_from(da) - x_bias, u0);
                        u1 = fma(sb * xd, f32::cast_from(db) - x_bias, u1);
                    } else {
                        u2 = fma(sa * xd, f32::cast_from(da) - x_bias, u2);
                        u3 = fma(sb * xd, f32::cast_from(db) - x_bias, u3);
                    }
                }
                b_idx += stride;
            }
        }

        let sg0 = plane_sum(g0);
        let sg1 = plane_sum(g1);
        let sg2 = plane_sum(g2);
        let sg3 = plane_sum(g3);
        let su0 = plane_sum(u0);
        let su1 = plane_sum(u1);
        let su2 = plane_sum(u2);
        let su3 = plane_sum(u3);
        if lane == 0usize {
            let f_base = rq_rel * 4usize;
            sh_fwht[f_base] = select(
                row0 < dff_u,
                moe_act_val(sg0, su0, alpha, limit, act_type),
                0.0f32,
            );
            sh_fwht[f_base + 1usize] = select(
                row0 + 1usize < dff_u,
                moe_act_val(sg1, su1, alpha, limit, act_type),
                0.0f32,
            );
            sh_fwht[f_base + 2usize] = select(
                row0 + 2usize < dff_u,
                moe_act_val(sg2, su2, alpha, limit, act_type),
                0.0f32,
            );
            sh_fwht[f_base + 3usize] = select(
                row0 + 3usize < dff_u,
                moe_act_val(sg3, su3, alpha, limit, act_type),
                0.0f32,
            );
        }
        rq_rel += n_planes;
    }

    let out_blk = tk * (dff_u / 32usize) + blk_x;
    moe_sh_fwht32_to_q8_1_blocksum(
        &mut sh_fwht,
        &mut sh_aux,
        tid,
        out_blk,
        act_q8_qs,
        act_q8_scales,
        act_q8_sums,
    );
}

/// Wave32 Row-Pair `dp4a + Q8_1_BlockSum` Stage-2 kernel for `U_PROG24` MoE (zero `dp4a(ones, xw)`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn moe_down_weighted_uprog24_blocksum_dp4a_rp_kernel(
    down_hi: &[Vector<u32, Const<2>>],
    down_lo: &[Vector<u32, Const<2>>],
    down_sc: &[u32],
    act_q8_qs: &[Vector<u32, Const<4>>],
    act_q8_scales: &[f32],
    act_q8_sums: &[i32],
    top_idx: &[u32],
    top_w: &[f32],
    shared_out: &[f32],
    shared_gate: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    dn_bp_v2_stride: u32,
    dn_sc_stride: u32,
    #[comptime] has_shared: bool,
    #[comptime] has_shared_gate: bool,
) {
    let rp = (CUBE_POS_X * (CUBE_DIM_X / PLANE_DIM) + PLANE_POS) as usize;
    let t = CUBE_POS_Z as usize;
    let ku = k_used as usize;
    let h_u = h as usize;
    let bpr = (d_ff as usize) / 32usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rq = rp / 2usize;
    let sub = rp % 2usize;
    let row0 = rp * 2usize;

    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;

    if row0 < h_u {
        let r1 = if row0 + 1usize < h_u {
            row0 + 1usize
        } else {
            row0
        };
        let s_sh = (sub * 16usize) as u32;
        let total_blocks = ku * bpr;
        let mut idx = lane;
        while idx < total_blocks {
            let slot = idx / bpr;
            let b_idx = idx - slot * bpr;
            let tk = t * ku + slot;
            let tw = top_w[tk];
            if tw != 0.0f32 {
                let exp = top_idx[tk] as usize;
                let dbp_off = exp * (dn_bp_v2_stride as usize);
                let dsc_off = exp * (dn_sc_stride as usize);
                let o0 = dbp_off + row0 * bpr;
                let o1 = dbp_off + r1 * bpr;
                let act_qs_off = tk * bpr * 2usize;
                let act_sc_off = tk * bpr;

                let mut dot_hi0 = 0i32;
                let mut dot_hi1 = 0i32;
                let hv0 = down_hi[o0 + b_idx];
                let hv1 = down_hi[o1 + b_idx];
                #[unroll]
                for half in 0..2usize {
                    let h0 = hv0.extract(half);
                    let h1 = hv1.extract(half);
                    let xv = act_q8_qs[act_qs_off + b_idx * 2usize + half];
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh = (k4 * 8usize) as u32;
                        dot_hi0 = dp4a(i32::reinterpret(spread_2bit_x4(h0 >> sh)), xw, dot_hi0);
                        dot_hi1 = dp4a(i32::reinterpret(spread_2bit_x4(h1 >> sh)), xw, dot_hi1);
                    }
                }
                let mut dot_lo0 = 0i32;
                let mut dot_lo1 = 0i32;
                let lv0 = down_lo[o0 + b_idx];
                let lv1 = down_lo[o1 + b_idx];
                #[unroll]
                for half in 0..2usize {
                    let l0 = lv0.extract(half);
                    let l1 = lv1.extract(half);
                    let xv = act_q8_qs[act_qs_off + b_idx * 2usize + half];
                    #[unroll]
                    for k4 in 0..4usize {
                        let xw = i32::reinterpret(xv.extract(k4));
                        let sh = (k4 * 8usize) as u32;
                        dot_lo0 = dp4a(i32::reinterpret(spread_2bit_x4(l0 >> sh)), xw, dot_lo0);
                        dot_lo1 = dp4a(i32::reinterpret(spread_2bit_x4(l1 >> sh)), xw, dot_lo1);
                    }
                }
                let dot0 = (dot_hi0 << 2i32) + dot_lo0;
                let dot1 = (dot_hi1 << 2i32) + dot_lo1;
                let sp = down_sc[dsc_off + rq * bpr + b_idx];
                let ws0 = tw * unpack_ue5m3(sp >> s_sh);
                let ws1 = tw * unpack_ue5m3(sp >> (s_sh + 8u32));
                let xd = act_q8_scales[act_sc_off + b_idx];
                let x_bias = 7.5f32 * f32::cast_from(act_q8_sums[act_sc_off + b_idx]);
                total0 = fma(ws0 * xd, f32::cast_from(dot0) - x_bias, total0);
                total1 = fma(ws1 * xd, f32::cast_from(dot1) - x_bias, total1);
            }
            idx += stride;
        }
    }

    let r0 = plane_sum(total0);
    let r1 = plane_sum(total1);
    if UNIT_POS_PLANE == 0u32 && row0 < h_u {
        let out_off = t * h_u + row0;
        let sg = if has_shared && has_shared_gate {
            1.0f32 / (1.0f32 + f32::exp(-shared_gate[t]))
        } else {
            f32::new(1.0f32)
        };
        out[out_off] = if has_shared {
            r0 + shared_out[out_off] * sg
        } else {
            r0
        };
        if row0 + 1usize < h_u {
            out[out_off + 1usize] = if has_shared {
                r1 + shared_out[out_off + 1usize] * sg
            } else {
                r1
            };
        }
    }
}

/// Fused Stage-1+Stage-2 `dp4a + Q8_1_BlockSum` forward for `U_PROG24` MoE (`batch >= 1`).
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_uprog24_q8_1_blocksum(
    dev: &UmaDevice,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && dev.plane_size_min >= 16
            && gate_hi.len.is_multiple_of(2)
            && gate_lo.len.is_multiple_of(2)
            && up_hi.len.is_multiple_of(2)
            && up_lo.len.is_multiple_of(2)
            && down_hi.len.is_multiple_of(2)
            && down_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && act_q8_qs.len.is_multiple_of(4),
        "moe_forward_uprog24_q8_1_blocksum requires h%32==0, d_ff%32==0, plane_size_min>=16, vec2 weights, vec4 q8_1"
    );
    let gu_bp_v2_stride = d_ff.div_ceil(4) * 4 * (h / 32);
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let dn_bp_v2_stride = h.div_ceil(4) * 4 * (d_ff / 32);
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let (has_shared_gate, sh_gate_buf) = match shared_gate {
        Some(g) => (true, g),
        None => (false, top_w),
    };
    let s1_cdim = if dev.profile.plane_dim >= 32 {
        dev.cube_dim_1d(256).max(32)
    } else {
        128
    };
    let row_pairs = h.div_ceil(2);
    let (s2_cdim, s2_cx, _) = rp_dp4a_grid(dev, row_pairs);
    unsafe {
        moe_gate_up_swiglu_uprog24_blocksum_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(32) as u32, (batch * k_used) as u32, 1),
            CubeDim::new_1d(s1_cdim),
            gate_hi.as_vec2_arg(),
            gate_lo.as_vec2_arg(),
            gate_sc.as_arg(),
            up_hi.as_vec2_arg(),
            up_lo.as_vec2_arg(),
            up_sc.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            x_q8_sums.as_arg(),
            top_idx.as_arg(),
            act_q8_qs.as_arg(),
            act_q8_scales.as_arg(),
            act_q8_sums.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            gu_bp_v2_stride as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            act_type,
        );
        moe_down_weighted_uprog24_blocksum_dp4a_rp_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(s2_cx, 1, batch as u32),
            CubeDim::new_1d(s2_cdim),
            down_hi.as_vec2_arg(),
            down_lo.as_vec2_arg(),
            down_sc.as_arg(),
            act_q8_qs.as_vec4_arg(),
            act_q8_scales.as_arg(),
            act_q8_sums.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            sh_gate_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_bp_v2_stride as u32,
            dn_sc_stride as u32,
            has_shared,
            has_shared_gate,
        );
    }
    dev.record_launch();
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
fn moe_forward_v3_rq_q8_1_blocksum_inner(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
    has_b1: bool,
) {
    if batch == 0 || k_used == 0 {
        return;
    }
    assert!(
        h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && dev.plane_size_min >= 16
            && gate_b2.len.is_multiple_of(4)
            && up_b2.len.is_multiple_of(4)
            && down_b2.len.is_multiple_of(4)
            && x_q8_qs.len.is_multiple_of(4)
            && act_q8_qs.len.is_multiple_of(4),
        "moe_forward_v3_rq_q8_1_blocksum requires h%32==0, d_ff%32==0, plane_size_min>=16, vec4/vec2 alignment"
    );
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let gu_b1_stride = gu_sc_stride;
    let gu_b2_stride = gu_sc_stride * 2;
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let dn_b1_v2_stride = dn_sc_stride * 2;
    let dn_b2_v2_stride = dn_sc_stride * 4;
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let (has_shared_gate, sh_gate_buf) = match shared_gate {
        Some(g) => (true, g),
        None => (false, top_w),
    };
    let s1_cdim = if dev.profile.plane_dim >= 32 {
        dev.cube_dim_1d(256).max(32)
    } else {
        128
    };
    let row_pairs = h.div_ceil(2);
    let (s2_cdim, s2_cx, _) = rp_dp4a_grid(dev, row_pairs);
    unsafe {
        moe_gate_up_swiglu_v3_rq_dp4a_blocksum_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(32) as u32, (batch * k_used) as u32, 1),
            CubeDim::new_1d(s1_cdim),
            gate_b2.as_vec4_arg(),
            gate_b1.as_vec4_arg(),
            gate_sc.as_arg(),
            up_b2.as_vec4_arg(),
            up_b1.as_vec4_arg(),
            up_sc.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            x_q8_sums.as_arg(),
            top_idx.as_arg(),
            act_q8_qs.as_arg(),
            act_q8_scales.as_arg(),
            act_q8_sums.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            gu_b2_stride as u32,
            gu_b1_stride as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            has_b1,
            act_type,
        );
        moe_down_v3_rp_dp4a_blocksum_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(s2_cx, 1, batch as u32),
            CubeDim::new_1d(s2_cdim),
            down_b2.as_vec2_arg(),
            down_b1.as_vec2_arg(),
            down_sc.as_arg(),
            act_q8_qs.as_vec4_arg(),
            act_q8_scales.as_arg(),
            act_q8_sums.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            sh_gate_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_b2_v2_stride as u32,
            dn_b1_v2_stride as u32,
            dn_sc_stride as u32,
            has_b1,
            has_shared,
            has_shared_gate,
        );
    }
    dev.record_launch();
    dev.record_launch();
}

/// Fused Stage-1+Stage-2 `dp4a + Q8_1_BlockSum` forward for `U3_SLICED` (`3.25 bpw`) MoE.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_u3_sliced_q8_1_blocksum(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
) {
    moe_forward_v3_rq_q8_1_blocksum_inner(
        dev,
        gate_b2,
        gate_b1,
        gate_sc,
        up_b2,
        up_b1,
        up_sc,
        down_b2,
        down_b1,
        down_sc,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        top_idx,
        top_w,
        act_q8_qs,
        act_q8_scales,
        act_q8_sums,
        shared_out,
        shared_gate,
        out,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        act_type,
        true,
    );
}

/// Fused Stage-1+Stage-2 `dp4a + Q8_1_BlockSum` forward for `U2_I8` (`2.25 bpw`) MoE.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_u2_i8_q8_1_blocksum(
    dev: &UmaDevice,
    gate_b2: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
) {
    moe_forward_v3_rq_q8_1_blocksum_inner(
        dev,
        gate_b2,
        gate_b2,
        gate_sc,
        up_b2,
        up_b2,
        up_sc,
        down_b2,
        down_b2,
        down_sc,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        top_idx,
        top_w,
        act_q8_qs,
        act_q8_scales,
        act_q8_sums,
        shared_out,
        shared_gate,
        out,
        batch,
        h,
        d_ff,
        k_used,
        alpha,
        limit,
        act_type,
        false,
    );
}
