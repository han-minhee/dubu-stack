use super::*;

/// Group-limited `noaux_tc` sigmoid MoE routing (Ling-3.3 / DeepSeek-V3 style).
/// Computes `scores = sigmoid(logits)`, `routing = scores + bias`, picks top `topk_group` groups
/// scored by the sum of top-2 `routing` values inside each group, selects top `k_used` experts
/// from those groups, gathers unbiased `scores`, optionally normalizes, and multiplies by `scale`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn moe_topk_sigmoid_bias_group_limited_kernel(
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
pub(in super::super) fn moe_topk_biased_mode(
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
pub(in super::super) fn moe_reduce_slots_with_shared_kernel(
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
pub(in super::super) fn moe_reduce_slots_with_shared_vec4_kernel(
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
pub(in super::super) fn launch_moe_reduce_slots_with_shared(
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
