use crate::kernels::backend::{Device, GpuBuffer};

use super::*;

mod biased_gemv;
mod group_reduce;
pub use biased_gemv::moe_router_gemv_topk_sigmoid_bias_b1;
pub use biased_gemv::moe_router_gemv_topk_sigmoid_bias_space_b1;
pub use biased_gemv::moe_router_gemv_topk_softmax_b1;
pub use biased_gemv::moe_router_gemv_topk_sqrtsoftplus_bias_b1;
pub use biased_gemv::moe_topk_sigmoid_bias;
pub(super) use biased_gemv::moe_topk_sigmoid_bias_kernel;
pub use biased_gemv::moe_topk_sigmoid_bias_space;
pub(super) use biased_gemv::moe_topk_sigmoid_bias_w32_kernel;
pub use biased_gemv::moe_topk_sqrtsoftplus_bias;
pub(super) use group_reduce::launch_moe_reduce_slots_with_shared;
pub(super) use group_reduce::moe_topk_biased_mode;
pub use group_reduce::moe_topk_sigmoid_bias_group_limited;

/// 100% GPU MoE top-k softmax + optional renorm + scaling (`batch` WGs, `CubeDim::new_1d(256)`).
/// Avoids CPU synchronization/readback for MoE routing in both decode and prefill.
#[cube(launch_unchecked)]
pub(super) fn moe_topk_softmax_kernel(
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

    let mut local_max = f32::new(-1.0e30);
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
    let mut row_max = f32::new(-1.0e30);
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
        let mut best_v = f32::new(-1.0e30);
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
            sh_probs[chosen_i] = f32::new(-2.0);
        }
        sync_cube();
    }

    if tid == 0usize {
        if tail_skip_ratio > 0.0f32 && k_u > 1usize {
            let thresh = sh_pick_w[0] * tail_skip_ratio;
            for slot in 1..k_u {
                if sh_pick_w[slot] < thresh {
                    sh_pick_w[slot] = f32::new(0.0);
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
pub(super) fn moe_topk_softmax_w32_kernel(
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
        f32::new(-1.0e30)
    };
    let mut p1 = if i1 < n_exp {
        logits[row_off + i1]
    } else {
        f32::new(-1.0e30)
    };
    let mut p2 = if i2 < n_exp {
        logits[row_off + i2]
    } else {
        f32::new(-1.0e30)
    };
    let mut p3 = if i3 < n_exp {
        logits[row_off + i3]
    } else {
        f32::new(-1.0e30)
    };
    let mut p4 = if i4 < n_exp {
        logits[row_off + i4]
    } else {
        f32::new(-1.0e30)
    };
    let mut p5 = if i5 < n_exp {
        logits[row_off + i5]
    } else {
        f32::new(-1.0e30)
    };
    let mut p6 = if i6 < n_exp {
        logits[row_off + i6]
    } else {
        f32::new(-1.0e30)
    };
    let mut p7 = if i7 < n_exp {
        logits[row_off + i7]
    } else {
        f32::new(-1.0e30)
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
                    pick_w[slot] = f32::new(0.0);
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
pub(super) fn moe_topk_softmax_w64_kernel(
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
        f32::new(-1.0e30)
    };
    let mut p1 = if i1 < n_exp {
        logits[row_off + i1]
    } else {
        f32::new(-1.0e30)
    };
    let mut p2 = if i2 < n_exp {
        logits[row_off + i2]
    } else {
        f32::new(-1.0e30)
    };
    let mut p3 = if i3 < n_exp {
        logits[row_off + i3]
    } else {
        f32::new(-1.0e30)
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
                    pick_w[slot] = f32::new(0.0);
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

/// Run 100% GPU softmax top-k selection (zero host sync).
#[allow(clippy::too_many_arguments)]
pub fn moe_topk_softmax(
    dev: &Device,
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
    dev: &Device,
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
    dev: &Device,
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
pub(super) fn moe_topk_softmax_dispatch(
    dev: &Device,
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
