use super::*;

// MoE Kernels: GPU Sigmoid+Bias Top-K & Zero-Drain Row-Quad/Row-Pair

#[cube]
#[inline]
pub(in super::super) fn moe_router_score(logit: f32, #[comptime] score_mode: u32) -> f32 {
    if score_mode == 0u32 || score_mode == 2u32 {
        1.0f32 / (1.0f32 + f32::exp(-logit))
    } else {
        let sp = f32::max(logit, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(logit)));
        f32::sqrt(f32::max(sp, 0.0f32))
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn moe_topk_sigmoid_bias_kernel(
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
pub(in super::super) fn moe_topk_sigmoid_bias_w32_kernel(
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
pub(in super::super) fn moe_router_gemv_topk_sigmoid_bias_b1_kernel(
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
pub(in super::super) fn moe_router_gemv_topk_softmax_b1_kernel(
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
pub(in super::super) fn moe_router_gemv_topk_biased_b1_mode(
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
