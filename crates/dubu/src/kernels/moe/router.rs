use crate::kernels::backend::{Device, GpuBuffer};

use super::*;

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

// MoE Kernels: GPU Sigmoid+Bias Top-K & Zero-Drain Row-Quad/Row-Pair

#[cube]
#[inline]
pub(super) fn moe_router_score(logit: f32, #[comptime] score_mode: u32) -> f32 {
    if score_mode == 0u32 || score_mode == 2u32 {
        1.0f32 / (1.0f32 + f32::exp(-logit))
    } else {
        let sp = f32::max(logit, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(logit)));
        f32::sqrt(f32::max(sp, 0.0f32))
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_topk_sigmoid_bias_kernel(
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
        let raw_l = logits[row_off + e];
        let p = moe_router_score(raw_l, score_mode);
        sh_probs[e] = p;
        let base_s = if comptime!(score_mode == 2u32) {
            raw_l
        } else {
            p
        };
        sh_scores[e] = if has_bias { base_s + bias[e] } else { base_s };
        e += cdim;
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
            sh_scores[chosen_i] = f32::new(-1.0e30);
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

/// Barrier-free 1-Wave32 top-K sigmoid+bias kernel for `n_experts <= 512` (`plane_dim == 32`).
/// Each lane keeps up to `n_chunks` (`8` for <=256, `16` for <=512) experts in registers and selects
/// top-K using `plane_max`/`plane_sum`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_topk_sigmoid_bias_w32_kernel(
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
    #[comptime] n_chunks: usize,
) {
    let t = CUBE_POS_X as usize;
    let tid = UNIT_POS_PLANE as usize;
    let n_exp = n_experts as usize;
    let k_u = k_used as usize;
    let row_off = t * n_exp;
    let out_base = t * k_u;

    let mut local_p = Array::<f32>::new(n_chunks);
    let mut local_s = Array::<f32>::new(n_chunks);
    let mut sel_w = Array::<f32>::new(MAX_TOPK_GPU);

    for j in 0..n_chunks {
        let ei = j * 32usize + tid;
        if ei < n_exp {
            let raw_l = logits[row_off + ei];
            let p = moe_router_score(raw_l, score_mode);
            local_p[j] = p;
            let base_s = if comptime!(score_mode == 2u32) {
                raw_l
            } else {
                p
            };
            local_s[j] = if has_bias { base_s + bias[ei] } else { base_s };
        } else {
            local_p[j] = 0.0f32;
            local_s[j] = f32::new(-1.0e30);
        }
    }

    let mut w_sum = 0.0f32;
    for slot in 0..k_u {
        let mut best_v = f32::new(-1.0e30);
        let mut best_j = 0usize;
        for j in 0..n_chunks {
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
            local_s[best_j] = f32::new(-1.0e30);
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
pub(super) fn moe_router_gemv_topk_sigmoid_bias_b1_kernel(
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
            let base_s = if comptime!(score_mode == 2u32) {
                logit
            } else {
                pr
            };
            sh_scores[e] = if has_bias { base_s + bias[e] } else { base_s };
        }
        e += n_planes;
    }
    sync_cube();

    for slot in 0..k_u {
        let mut best_v = f32::new(-1.0e30);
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
            sh_scores[chosen_i] = f32::new(-1.0e30);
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
pub(super) fn moe_router_gemv_topk_softmax_b1_kernel(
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
        let mut best_v = f32::new(-1.0e30);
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
            sh_logits[chosen_i] = f32::new(-1.0e30);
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
    dev: &Device,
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
    moe_router_gemv_topk_sigmoid_bias_space_b1(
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
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn moe_router_gemv_topk_sigmoid_bias_space_b1(
    dev: &Device,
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
    bias_on_logits: bool,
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
        if bias_on_logits { 2 } else { 0 },
    );
}

#[allow(clippy::too_many_arguments)]
pub fn moe_router_gemv_topk_sqrtsoftplus_bias_b1(
    dev: &Device,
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
pub(super) fn moe_router_gemv_topk_biased_b1_mode(
    dev: &Device,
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
    dev: &Device,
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
    dev: &Device,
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
    moe_topk_sigmoid_bias_space(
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
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn moe_topk_sigmoid_bias_space(
    dev: &Device,
    router_logits: &GpuBuffer,
    bias: Option<&GpuBuffer>,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    k_used: usize,
    renorm: bool,
    weight_scale: f32,
    bias_on_logits: bool,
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
        if bias_on_logits { 2 } else { 0 },
    );
}

#[allow(clippy::too_many_arguments)]
pub fn moe_topk_sqrtsoftplus_bias(
    dev: &Device,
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

/// Group-limited `noaux_tc` sigmoid MoE routing (Ling-3.3 / DeepSeek-V3 style).
/// Computes `scores = sigmoid(logits)`, `routing = scores + bias`, picks top `topk_group` groups
/// scored by the sum of top-2 `routing` values inside each group, selects top `k_used` experts
/// from those groups, gathers unbiased `scores`, optionally normalizes, and multiplies by `scale`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_topk_sigmoid_bias_group_limited_kernel(
    router_logits: &[f32],
    bias: &[f32],
    top_idx: &mut [u32],
    top_w: &mut [f32],
    n_experts: u32,
    k_used: u32,
    n_group: u32,
    topk_group: u32,
    weight_scale: f32,
    #[comptime] has_bias: bool,
    #[comptime] renorm: bool,
) {
    let t = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let n_exp = n_experts as usize;
    let ku = k_used as usize;
    let ng = n_group as usize;
    let kg = topk_group as usize;
    let row_off = t * n_exp;
    let out_off = t * ku;

    let mut sh_scores = Shared::<[f32]>::new_slice(MAX_EXPERTS_GPU);
    let mut sh_routing = Shared::<[f32]>::new_slice(MAX_EXPERTS_GPU);
    let mut sh_gscore = Shared::<[f32]>::new_slice(64usize);
    let mut sh_gmask = Shared::<[u32]>::new_slice(64usize);

    let mut i = tid;
    while i < n_exp {
        let s = 1.0f32 / (1.0f32 + f32::exp(-router_logits[row_off + i]));
        let b = if has_bias { bias[i] } else { f32::new(0.0) };
        sh_scores[i] = s;
        sh_routing[i] = s + b;
        i += CUBE_DIM_X as usize;
    }
    sync_cube();

    if tid == 0usize {
        if ng > 0usize && kg > 0usize && kg < ng && ng <= 64usize {
            let g_size = n_exp / ng;
            for g in 0..ng {
                let mut m1 = f32::new(-1.0e30);
                let mut m2 = f32::new(-1.0e30);
                let base = g * g_size;
                for j in 0..g_size {
                    let v = sh_routing[base + j];
                    if v > m1 {
                        m2 = m1;
                        m1 = v;
                    } else if v > m2 {
                        m2 = v;
                    }
                }
                sh_gscore[g] = m1 + select(g_size > 1usize, m2, 0.0f32);
                sh_gmask[g] = 0u32;
            }
            for _ in 0..kg {
                let mut best_g = 0usize;
                let mut best_v = f32::new(-1.0e30);
                for g in 0..ng {
                    if sh_gmask[g] == 0u32 && sh_gscore[g] > best_v {
                        best_v = sh_gscore[g];
                        best_g = g;
                    }
                }
                sh_gmask[best_g] = 1u32;
            }
            for g in 0..ng {
                if sh_gmask[g] == 0u32 {
                    let base = g * g_size;
                    for j in 0..g_size {
                        sh_routing[base + j] = f32::new(-1.0e30);
                    }
                }
            }
        }

        let mut w_sum = 0.0f32;
        for s in 0..ku {
            let mut best_idx = 0usize;
            let mut best_v = f32::new(-1.0e30);
            for e in 0..n_exp {
                let v = sh_routing[e];
                if v > best_v {
                    best_v = v;
                    best_idx = e;
                }
            }
            sh_routing[best_idx] = f32::new(-1.0e30);
            top_idx[out_off + s] = best_idx as u32;
            let sc = sh_scores[best_idx];
            top_w[out_off + s] = sc;
            w_sum += sc;
        }
        let scale = if renorm && ku > 1usize {
            weight_scale / (w_sum + 1.0e-20_f32)
        } else {
            weight_scale
        };
        for s in 0..ku {
            top_w[out_off + s] *= scale;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn moe_topk_sigmoid_bias_group_limited(
    dev: &Device,
    router_logits: &GpuBuffer,
    bias: Option<&GpuBuffer>,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    k_used: usize,
    n_group: usize,
    topk_group: usize,
    renorm: bool,
    weight_scale: f32,
) {
    assert!(
        n_experts <= MAX_EXPERTS_GPU && k_used <= MAX_TOPK_GPU && k_used <= n_experts,
        "moe_topk_sigmoid_bias_group_limited unsupported shape: n_experts={n_experts}, k_used={k_used}"
    );
    if batch == 0 {
        return;
    }
    let has_bias = bias.is_some();
    let bias_buf = bias.unwrap_or(router_logits);
    let cube_dim = dev.cube_dim_1d(256.min(n_experts.max(32) as u32));
    unsafe {
        moe_topk_sigmoid_bias_group_limited_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            router_logits.as_arg(),
            bias_buf.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            n_experts as u32,
            k_used as u32,
            n_group as u32,
            topk_group as u32,
            weight_scale,
            has_bias,
            renorm,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub(super) fn moe_topk_biased_mode(
    dev: &Device,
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
    if dev.has_fixed_plane_dim(32) && n_experts <= 512 {
        let n_chunks = if n_experts <= 256 { 8usize } else { 16usize };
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
                n_chunks,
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

#[cube(launch_unchecked)]
pub(super) fn moe_reduce_slots_with_shared_kernel(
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
pub(super) fn moe_reduce_slots_with_shared_vec4_kernel(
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
pub(super) fn launch_moe_reduce_slots_with_shared(
    dev: &Device,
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
