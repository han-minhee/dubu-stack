use crate::kernels::backend::{Device, GpuBuffer};

use super::*;

/// DeepSeek V4.1 mHC split + Sinkhorn doubly-stochastic manifold projection:
/// For each token `t` (`CUBE_POS_X`):
///   `raw_mixes[t]` has `2*hc + hc*hc` floats (`[pre, post, comb]`)
///   `hc_scale` has `[s_pre, s_post, s_comb]`
///   `hc_base` has `2*hc + hc*hc` floats
#[cube(launch_unchecked)]
pub(super) fn dsv41_mhc_split_sinkhorn_kernel(
    raw_mixes: &[f32],
    hc_scale: &[f32],
    hc_base: &[f32],
    pre_out: &mut [f32],
    post_out: &mut [f32],
    comb_out: &mut [f32],
    hc: u32,
    eps: f32,
    sinkhorn_iters: u32,
) {
    let t = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let hc_u = hc as usize;
    let mix_dim = (2usize + hc_u) * hc_u;
    let raw_base = t * mix_dim;

    let s_pre = hc_scale[0];
    let s_post = hc_scale[1];
    let s_comb = hc_scale[2];

    if tid < hc_u {
        let p_in = raw_mixes[raw_base + tid] * s_pre + hc_base[tid];
        pre_out[t * hc_u + tid] = 1.0f32 / (1.0f32 + f32::exp(-p_in)) + eps;

        let q_in = raw_mixes[raw_base + hc_u + tid] * s_post + hc_base[hc_u + tid];
        post_out[t * hc_u + tid] = 2.0f32 / (1.0f32 + f32::exp(-q_in));
    }

    // Comb matrix [dst_hc (fastest? ne0), src_hc (ne1)] in flattened hc*hc
    // Stored as comb[src * hc + dst] matching ggml ne0=dst, ne1=src!
    let mut mat = Shared::<[f32]>::new_slice(MAX_HC * MAX_HC);
    let comb_off = 2usize * hc_u;
    let n_mat = hc_u * hc_u;
    if tid < n_mat {
        mat[tid] = raw_mixes[raw_base + comb_off + tid] * s_comb + hc_base[comb_off + tid];
    }
    sync_cube();

    // Row-wise softmax over dst (`src` fixed, `dst` in 0..hc) then + eps
    if tid < hc_u {
        let src = tid;
        let row = src * hc_u;
        let mut mx = f32::new(-1.0e30);
        for dst in 0..hc_u {
            mx = f32::max(mx, mat[row + dst]);
        }
        let mut s = 0.0f32;
        for dst in 0..hc_u {
            let e = f32::exp(mat[row + dst] - mx);
            mat[row + dst] = e;
            s += e;
        }
        for dst in 0..hc_u {
            mat[row + dst] = mat[row + dst] / s + eps;
        }
    }
    sync_cube();

    // Sinkhorn: norm_cols once, then (iters - 1) times (norm_rows, norm_cols).
    if tid < hc_u {
        let dst = tid;
        let mut col_sum = 0.0f32;
        for src in 0..hc_u {
            col_sum += mat[src * hc_u + dst];
        }
        col_sum += eps;
        for src in 0..hc_u {
            mat[src * hc_u + dst] = mat[src * hc_u + dst] / col_sum;
        }
    }
    sync_cube();

    let extra_iters = (sinkhorn_iters as usize).saturating_sub(1usize);
    for _it in 0..extra_iters {
        if tid < hc_u {
            let src = tid;
            let row = src * hc_u;
            let mut row_sum = 0.0f32;
            for dst in 0..hc_u {
                row_sum += mat[row + dst];
            }
            row_sum += eps;
            for dst in 0..hc_u {
                mat[row + dst] = mat[row + dst] / row_sum;
            }
        }
        sync_cube();

        if tid < hc_u {
            let dst = tid;
            let mut col_sum = 0.0f32;
            for src in 0..hc_u {
                col_sum += mat[src * hc_u + dst];
            }
            col_sum += eps;
            for src in 0..hc_u {
                mat[src * hc_u + dst] = mat[src * hc_u + dst] / col_sum;
            }
        }
        sync_cube();
    }

    if tid < n_mat {
        comb_out[t * n_mat + tid] = mat[tid];
    }
}

/// DeepSeek V4.1 mHC pre collapse: `out[t, d] = sum_s streams[t, s, d] * pre_w[t, s]`.
#[cube(launch_unchecked)]
pub(super) fn dsv41_mhc_pre_kernel(
    streams: &[f32],
    pre_w: &[f32],
    out: &mut [f32],
    batch: u32,
    hc: u32,
    hidden: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let h_u = hidden as usize;
    let hc_u = hc as usize;
    if idx < (batch as usize) * h_u {
        let t = idx / h_u;
        let d = idx % h_u;
        let mut acc = 0.0f32;
        for s in 0..hc_u {
            acc += streams[(t * hc_u + s) * h_u + d] * pre_w[t * hc_u + s];
        }
        out[idx] = acc;
    }
}

/// DeepSeek V4.1 mHC post update:
/// `out_streams[t, dst, d] = block_out[t, d] * post_w[t, dst] + sum_src residual[t, src, d] * comb[t, src * hc + dst]`.
#[cube(launch_unchecked)]
pub(super) fn dsv41_mhc_post_kernel(
    block_out: &[f32],
    peer: &[u32],
    residual: &[f32],
    post_w: &[f32],
    comb_w: &[f32],
    out_streams: &mut [f32],
    batch: u32,
    hc: u32,
    hidden: u32,
    #[comptime] add_peer: bool,
) {
    let idx = ABSOLUTE_POS as usize;
    let h_u = hidden as usize;
    let hc_u = hc as usize;
    if idx < (batch as usize) * hc_u * h_u {
        let d = idx % h_u;
        let ts = idx / h_u;
        let t = ts / hc_u;
        let dst = ts % hc_u;
        let pos = t * h_u + d;
        let mut block = block_out[pos];
        if comptime!(add_peer) {
            let word = peer[pos / 2];
            if pos % 2 == 0 {
                block += crate::kernels::fp16_util::unpack_bf16_lo(word);
            } else {
                block += crate::kernels::fp16_util::unpack_bf16_hi(word);
            }
        }
        let mut acc = block * post_w[t * hc_u + dst];
        for src in 0..hc_u {
            acc += residual[(t * hc_u + src) * h_u + d] * comb_w[(t * hc_u + src) * hc_u + dst];
        }
        out_streams[idx] = acc;
    }
}

/// Inkling 2 Block Attention Residuals (`mix` over depth bank `[n_states, batch, hidden]`):
/// Normalizes each state in the bank along `hidden`, dots with `queries[n_queries, hidden]`,
/// softmaxes across depth with `1 / sqrt(hidden)`, and sums weighted normalized states into `out[n_queries, batch, hidden]`.
#[cube(launch_unchecked)]
pub(super) fn depth_mix_kernel(
    states_flat: &[f32],
    queries: &[f32],
    out: &mut [f32],
    n_states: u32,
    _n_queries: u32,
    batch: u32,
    hidden: u32,
    eps: f32,
) {
    let q_idx = CUBE_POS_X as usize;
    let t = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let ns = n_states as usize;
    let h_u = hidden as usize;
    let b_u = batch as usize;
    let scale = 1.0f32 / f32::sqrt(f32::cast_from(hidden));

    let mut sh_inv = Shared::<[f32]>::new_slice(MAX_DEPTH_BLOCKS);
    let mut sh_logits = Shared::<[f32]>::new_slice(MAX_DEPTH_BLOCKS);
    let mut sh_ss = Shared::<[f32]>::new_slice(MAX_PLANES);
    let mut sh_dot = Shared::<[f32]>::new_slice(MAX_PLANES);
    let n_planes = cdim / (PLANE_DIM as usize);

    // 1. Compute inv_rms and dot(norm(state[s, t]), query[q_idx]) for every state s.
    for s in 0..ns {
        let row_off = (s * b_u + t) * h_u;
        let mut ss_local = 0.0f32;
        let mut dot_local = 0.0f32;
        let mut c = tid;
        while c < h_u {
            let v = states_flat[row_off + c];
            ss_local += v * v;
            dot_local += v * queries[q_idx * h_u + c];
            c += cdim;
        }
        // Keep both reductions live until the entire workgroup has read them.
        let p_ss = plane_sum(ss_local);
        let p_dot = plane_sum(dot_local);
        if UNIT_POS_PLANE == 0u32 {
            sh_ss[PLANE_POS as usize] = p_ss;
            sh_dot[PLANE_POS as usize] = p_dot;
        }
        sync_cube();
        let mut ss_tot = 0.0f32;
        let mut dot_tot = 0.0f32;
        for p in 0..n_planes {
            ss_tot += sh_ss[p];
            dot_tot += sh_dot[p];
        }
        let inv_rms = 1.0f32 / f32::sqrt(ss_tot / f32::cast_from(hidden) + eps);
        if tid == 0usize {
            sh_inv[s] = inv_rms;
            sh_logits[s] = dot_tot * inv_rms * scale;
        }
        sync_cube();
    }

    // 2. Softmax across s in 0..ns (tiny array, compute identically across threads from sh_logits).
    let mut mx = f32::new(-1.0e30);
    for s in 0..ns {
        mx = f32::max(mx, sh_logits[s]);
    }
    let mut sum_w = 0.0f32;
    for s in 0..ns {
        sum_w += f32::exp(sh_logits[s] - mx);
    }
    sync_cube();
    if tid < ns {
        sh_logits[tid] = f32::exp(sh_logits[tid] - mx) / sum_w;
    }
    sync_cube();

    // 3. Accumulate weighted normalized states into out[(q_idx * batch + t) * hidden + c]
    let out_off = (q_idx * b_u + t) * h_u;
    let mut c2 = tid;
    while c2 < h_u {
        let mut acc = 0.0f32;
        for s in 0..ns {
            let v = states_flat[(s * b_u + t) * h_u + c2] * sh_inv[s];
            acc += sh_logits[s] * v;
        }
        out[out_off + c2] = acc;
        c2 += cdim;
    }
}

/// Inkling 2 Looped cross-pass gated control with offsets:
/// `out[out_off + i] = (1 - tanh(forget[i])) * cur[cur_off + i] + tanh(gain[i]) * msg[msg_off + i]`.
#[cube(launch_unchecked)]
pub(super) fn loop_gate_blend_kernel(
    cur: &[f32],
    msg: &[f32],
    forget: &[f32],
    gain: &[f32],
    out: &mut [f32],
    cur_off: u32,
    msg_off: u32,
    out_off: u32,
    total: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (total as usize) {
        let f_w = tanh_safe(forget[idx]);
        let g_w = tanh_safe(gain[idx]);
        out[(out_off as usize) + idx] =
            (1.0f32 - f_w) * cur[(cur_off as usize) + idx] + g_w * msg[(msg_off as usize) + idx];
    }
}

/// Zero-barrier Wave32 Sinkhorn doubly-stochastic manifold projection specialized for `hc == 4`.
/// Lanes `0..16` hold the `4x4` matrix in registers (`src = lane / 4`, `dst = lane % 4`),
/// replacing `2 * sinkhorn_iters + 2` workgroup barriers and shared memory with `plane_shuffle_xor`.
#[cube(launch_unchecked)]
pub(super) fn dsv41_mhc_split_sinkhorn_hc4_w32_kernel(
    raw_mixes: &[f32],
    hc_scale: &[f32],
    hc_base: &[f32],
    pre_out: &mut [f32],
    post_out: &mut [f32],
    comb_out: &mut [f32],
    eps: f32,
    sinkhorn_iters: u32,
) {
    let t = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let raw_base = t * 24usize;
    let s_pre = hc_scale[0];
    let s_post = hc_scale[1];
    let s_comb = hc_scale[2];

    if lane < 4usize {
        let p_in = raw_mixes[raw_base + lane] * s_pre + hc_base[lane];
        pre_out[t * 4usize + lane] = 1.0f32 / (1.0f32 + f32::exp(-p_in)) + eps;
        let q_in = raw_mixes[raw_base + 4usize + lane] * s_post + hc_base[4usize + lane];
        post_out[t * 4usize + lane] = 2.0f32 / (1.0f32 + f32::exp(-q_in));
    }

    let mut v = if lane < 16usize {
        raw_mixes[raw_base + 8usize + lane] * s_comb + hc_base[8usize + lane]
    } else {
        -1.0e30f32
    };

    // Row-wise softmax over dst (lanes xor 1, 2) + eps
    let mut mx = f32::max(v, plane_shuffle_xor(v, 1u32));
    mx = f32::max(mx, plane_shuffle_xor(mx, 2u32));
    let e = if lane < 16usize {
        f32::exp(v - mx)
    } else {
        0.0f32
    };
    let mut s = e + plane_shuffle_xor(e, 1u32);
    s += plane_shuffle_xor(s, 2u32);
    v = if lane < 16usize { e / s + eps } else { 0.0f32 };

    // Initial col norm (lanes xor 4, 8)
    let mut cs = v + plane_shuffle_xor(v, 4u32);
    cs += plane_shuffle_xor(cs, 8u32);
    v = if lane < 16usize {
        v / (cs + eps)
    } else {
        0.0f32
    };

    let extra_iters = (sinkhorn_iters as usize).saturating_sub(1usize);
    for _it in 0..extra_iters {
        let mut rs = v + plane_shuffle_xor(v, 1u32);
        rs += plane_shuffle_xor(rs, 2u32);
        v = if lane < 16usize {
            v / (rs + eps)
        } else {
            0.0f32
        };

        let mut cs2 = v + plane_shuffle_xor(v, 4u32);
        cs2 += plane_shuffle_xor(cs2, 8u32);
        v = if lane < 16usize {
            v / (cs2 + eps)
        } else {
            0.0f32
        };
    }

    if lane < 16usize {
        comb_out[t * 16usize + lane] = v;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn dsv41_mhc_split_sinkhorn(
    dev: &Device,
    raw_mixes: &GpuBuffer,
    hc_scale: &GpuBuffer,
    hc_base: &GpuBuffer,
    pre_out: &GpuBuffer,
    post_out: &GpuBuffer,
    comb_out: &GpuBuffer,
    batch: usize,
    hc: usize,
    eps: f32,
    sinkhorn_iters: usize,
) {
    assert!(hc <= MAX_HC, "hc={hc} exceeds MAX_HC={MAX_HC}");
    if hc == 4 && dev.has_fixed_plane_dim(32) {
        unsafe {
            dsv41_mhc_split_sinkhorn_hc4_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, 1, 1),
                CubeDim::new_1d(32),
                raw_mixes.as_arg(),
                hc_scale.as_arg(),
                hc_base.as_arg(),
                pre_out.as_arg(),
                post_out.as_arg(),
                comb_out.as_arg(),
                eps,
                sinkhorn_iters as u32,
            );
        }
        dev.record_launch();
        return;
    }
    let cube_dim = ((hc * hc) as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        dsv41_mhc_split_sinkhorn_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            raw_mixes.as_arg(),
            hc_scale.as_arg(),
            hc_base.as_arg(),
            pre_out.as_arg(),
            post_out.as_arg(),
            comb_out.as_arg(),
            hc as u32,
            eps,
            sinkhorn_iters as u32,
        );
    }
    dev.record_launch();
}

pub fn dsv41_mhc_pre(
    dev: &Device,
    streams: &GpuBuffer,
    pre_w: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    hc: usize,
    hidden: usize,
) {
    let total = batch * hidden;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        dsv41_mhc_pre_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            streams.as_arg(),
            pre_w.as_arg(),
            out.as_arg(),
            batch as u32,
            hc as u32,
            hidden as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn dsv41_mhc_post(
    dev: &Device,
    block_out: &GpuBuffer,
    residual: &GpuBuffer,
    post_w: &GpuBuffer,
    comb_w: &GpuBuffer,
    out_streams: &GpuBuffer,
    batch: usize,
    hc: usize,
    hidden: usize,
) {
    dsv41_mhc_post_with_peer(
        dev,
        block_out,
        None,
        residual,
        post_w,
        comb_w,
        out_streams,
        batch,
        hc,
        hidden,
    );
}

/// Fuse the peer addition into mHC so TP decode avoids a separate launch and block writeback.
#[allow(clippy::too_many_arguments)]
pub fn dsv41_mhc_post_with_peer(
    dev: &Device,
    block_out: &GpuBuffer,
    peer: Option<&GpuBuffer>,
    residual: &GpuBuffer,
    post_w: &GpuBuffer,
    comb_w: &GpuBuffer,
    out_streams: &GpuBuffer,
    batch: usize,
    hc: usize,
    hidden: usize,
) {
    let total = batch * hc * hidden;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        dsv41_mhc_post_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            block_out.as_arg(),
            peer.unwrap_or(block_out).as_arg(),
            residual.as_arg(),
            post_w.as_arg(),
            comb_w.as_arg(),
            out_streams.as_arg(),
            batch as u32,
            hc as u32,
            hidden as u32,
            peer.is_some(),
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn depth_mix(
    dev: &Device,
    states_flat: &GpuBuffer,
    queries: &GpuBuffer,
    out: &GpuBuffer,
    n_states: usize,
    n_queries: usize,
    batch: usize,
    hidden: usize,
    eps: f32,
) {
    assert!(
        n_states <= MAX_DEPTH_BLOCKS,
        "depth_mix n_states={n_states} exceeds MAX_DEPTH_BLOCKS={MAX_DEPTH_BLOCKS}"
    );
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        depth_mix_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_queries as u32, batch as u32, 1),
            CubeDim::new_1d(cube_dim),
            states_flat.as_arg(),
            queries.as_arg(),
            out.as_arg(),
            n_states as u32,
            n_queries as u32,
            batch as u32,
            hidden as u32,
            eps,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn loop_gate_blend_offset(
    dev: &Device,
    cur: &GpuBuffer,
    cur_off: usize,
    msg: &GpuBuffer,
    msg_off: usize,
    forget: &GpuBuffer,
    gain: &GpuBuffer,
    out: &GpuBuffer,
    out_off: usize,
    total_elems: usize,
) {
    let cubes = (total_elems as u32).div_ceil(256);
    unsafe {
        loop_gate_blend_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            cur.as_arg(),
            msg.as_arg(),
            forget.as_arg(),
            gain.as_arg(),
            out.as_arg(),
            cur_off as u32,
            msg_off as u32,
            out_off as u32,
            total_elems as u32,
        );
    }
    dev.record_launch();
}

pub fn loop_gate_blend(
    dev: &Device,
    cur: &GpuBuffer,
    msg: &GpuBuffer,
    forget: &GpuBuffer,
    gain: &GpuBuffer,
    out: &GpuBuffer,
    total_elems: usize,
) {
    loop_gate_blend_offset(dev, cur, 0, msg, 0, forget, gain, out, 0, total_elems);
}

#[cube(launch_unchecked)]
pub(super) fn hy4_hc_mix_params_kernel(
    mixes: &[f32],
    hc_scale: &[f32],
    hc_base: &[f32],
    pre_out: &mut [f32],
    post_out: &mut [f32],
    hc: u32,
    eps: f32,
    magnitude: f32,
    #[comptime] is_head: bool,
) {
    let t = CUBE_POS_X as usize;
    let s = UNIT_POS_X as usize;
    let hc_u = hc as usize;
    if s >= hc_u {
        terminate!();
    }
    let m_stride = if is_head { hc_u } else { hc_u * 2usize };
    let pre_raw = mixes[t * m_stride + s] * hc_scale[0usize] + hc_base[s];
    pre_out[t * hc_u + s] = 1.0f32 / (1.0f32 + f32::exp(-pre_raw)) + eps;
    if !is_head {
        let post_raw = mixes[t * m_stride + hc_u + s] * hc_scale[1usize] + hc_base[hc_u + s];
        post_out[t * hc_u + s] = (1.0f32 / (1.0f32 + f32::exp(-post_raw))) * magnitude + eps;
    }
}

/// HY4-Flash HC parameter activation (no Sinkhorn/comb):
/// `pre = sigmoid(mix[..hc] * scale[0] + base[..hc]) + eps`,
/// `post = sigmoid(mix[hc..] * scale[1] + base[hc..]) * magnitude + eps`.
#[allow(clippy::too_many_arguments)]
pub fn hy4_hc_mix_params(
    dev: &Device,
    mixes: &GpuBuffer,
    hc_scale: &GpuBuffer,
    hc_base: &GpuBuffer,
    pre_out: &GpuBuffer,
    post_out: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    eps: f32,
    magnitude: f32,
) {
    let is_head = post_out.is_none();
    let p_out = post_out.unwrap_or(pre_out);
    unsafe {
        hy4_hc_mix_params_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(hc.max(1) as u32),
            mixes.as_arg(),
            hc_scale.as_arg(),
            hc_base.as_arg(),
            pre_out.as_arg(),
            p_out.as_arg(),
            hc as u32,
            eps,
            magnitude,
            is_head,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
pub(super) fn hy4_hc_post_add_kernel(
    block_out: &[f32],
    post_w: &[f32],
    streams: &mut [f32],
    batch: u32,
    hc: u32,
    hidden: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let b_u = batch as usize;
    let hc_u = hc as usize;
    let h_u = hidden as usize;
    let total = b_u * hc_u * h_u;
    if idx < total {
        let d = idx % h_u;
        let ts = idx / h_u;
        let t = ts / hc_u;
        streams[idx] += block_out[t * h_u + d] * post_w[ts];
    }
}

/// In-place identity-comb HY4 HC post update: `streams[t, s, d] += block_out[t, d] * post[t, s]`.
pub fn hy4_hc_post_add(
    dev: &Device,
    block_out: &GpuBuffer,
    post_w: &GpuBuffer,
    streams: &mut GpuBuffer,
    batch: usize,
    hc: usize,
    hidden: usize,
) {
    let total = batch * hc * hidden;
    let cubes = (total as u32).div_ceil(256).max(1);
    unsafe {
        hy4_hc_post_add_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            block_out.as_arg(),
            post_w.as_arg(),
            streams.as_arg(),
            batch as u32,
            hc as u32,
            hidden as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
pub(super) fn hy4_engram_norm_rows_kernel(
    rows: &[f32],
    lookup_norm: &[f32],
    valid: &[f32],
    out: &mut [f32],
    n_cols: u32,
    head_dim: u32,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let nc = n_cols as usize;
    let hd = head_dim as usize;
    let col = row % nc;
    let row_off = row * hd;
    let w_off = col * hd;
    let v_mask = valid[row];

    let mut local_ss = 0.0f32;
    let mut d = tid;
    while d < hd {
        let x = rows[row_off + d];
        local_ss += x * x;
        d += cdim;
    }
    let plane_ss = plane_sum(local_ss);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_ss;
    }
    sync_cube();
    let n_planes = cdim / (PLANE_DIM as usize);
    let mut total_ss = 0.0f32;
    for p in 0..n_planes {
        total_ss += shared[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_ss / f32::cast_from(head_dim) + HY4_ENGRAM_EPS);

    let mut d2 = tid;
    while d2 < hd {
        out[row_off + d2] = rows[row_off + d2] * inv_rms * lookup_norm[w_off + d2] * v_mask;
        d2 += cdim;
    }
}

/// Normalize looked-up Engram rows `[batch, n_cols, head_dim]` with `lookup_norm [n_cols, head_dim]`
/// and mask with `valid [batch, n_cols]`, emitting `[batch, n_cols * head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn hy4_engram_norm_rows(
    dev: &Device,
    rows: &GpuBuffer,
    lookup_norm: &GpuBuffer,
    valid: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_cols: usize,
    head_dim: usize,
) {
    let p = dev.profile.plane_dim.max(1);
    let desired = (head_dim as u32).clamp(p, 256);
    let cube_dim = desired.div_ceil(p).saturating_mul(p).clamp(p, 256);
    unsafe {
        hy4_engram_norm_rows_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static((batch * n_cols) as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            rows.as_arg(),
            lookup_norm.as_arg(),
            valid.as_arg(),
            out.as_arg(),
            n_cols as u32,
            head_dim as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn hy4_engram_gate_delta_add_kernel(
    streams: &mut [f32],
    kv: &[f32],
    kv_bias: &[f32],
    egate: &[f32],
    pre_gamma: &[f32],
    hc_scale: &[f32],
    valid: &[f32],
    hc: u32,
    h: u32,
    n_cols: u32,
) {
    let t = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let hc_u = hc as usize;
    let h_u = h as usize;
    let nc = n_cols as usize;
    let kv_stride = (hc_u + 1usize) * h_u;
    let kv_base = t * kv_stride;
    let val_off = kv_base + hc_u * h_u;
    let vb_off = hc_u * h_u;

    let mut sh_sig = Shared::<[f32]>::new_slice(MAX_HY4_ENGRAM_H);
    let mut sh_red = Shared::<[f32]>::new_slice(MAX_PLANES);
    let mut sh_red2 = Shared::<[f32]>::new_slice(MAX_PLANES);
    let mut sh_red3 = Shared::<[f32]>::new_slice(MAX_PLANES);

    let mut any_v = 0.0f32;
    if tid == 0usize {
        for c in 0..nc {
            any_v += valid[t * nc + c];
        }
        sh_red3[0usize] = select(any_v > 0.0f32, 1.0f32, 0.0f32);
    }
    let mut val_ss = 0.0f32;
    let mut d = tid;
    while d < h_u {
        let v = kv[val_off + d] + kv_bias[vb_off + d];
        sh_sig[d] = v;
        val_ss += v * v;
        d += cdim;
    }
    let p_vss = plane_sum(val_ss);
    if UNIT_POS_PLANE == 0u32 {
        sh_red[PLANE_POS as usize] = p_vss;
    }
    sync_cube();
    let n_planes = cdim / (PLANE_DIM as usize);
    let mut tot_vss = 0.0f32;
    for p in 0..n_planes {
        tot_vss += sh_red[p];
    }
    let any_mask = sh_red3[0usize];
    if any_mask == 0.0f32 {
        terminate!();
    }
    let inv_rms_val = 1.0f32 / f32::sqrt(tot_vss / f32::cast_from(h) + HY4_ENGRAM_EPS);
    let mut d2 = tid;
    while d2 < h_u {
        sh_sig[d2] = sh_sig[d2] * inv_rms_val * pre_gamma[d2];
        d2 += cdim;
    }
    sync_cube();

    let inv_sqrt_h = 1.0f32 / f32::sqrt(f32::cast_from(h));
    for s in 0..hc_u {
        let s_off = s * h_u;
        let x_off = (t * hc_u + s) * h_u;
        let k_off = kv_base + s_off;

        let mut x_ss = 0.0f32;
        let mut k_ss = 0.0f32;
        let mut i = tid;
        while i < h_u {
            let xv = streams[x_off + i];
            let kv_v = kv[k_off + i] + kv_bias[s_off + i];
            x_ss += xv * xv;
            k_ss += kv_v * kv_v;
            i += cdim;
        }
        let px = plane_sum(x_ss);
        let pk = plane_sum(k_ss);
        if UNIT_POS_PLANE == 0u32 {
            sh_red[PLANE_POS as usize] = px;
            sh_red2[PLANE_POS as usize] = pk;
        }
        sync_cube();
        let mut tx = 0.0f32;
        let mut tk = 0.0f32;
        for p in 0..n_planes {
            tx += sh_red[p];
            tk += sh_red2[p];
        }
        let inv_rx = 1.0f32 / f32::sqrt(tx / f32::cast_from(h) + HY4_ENGRAM_EPS);
        let inv_rk = 1.0f32 / f32::sqrt(tk / f32::cast_from(h) + HY4_ENGRAM_EPS);

        let mut local_dot = 0.0f32;
        let mut i2 = tid;
        while i2 < h_u {
            let xn = streams[x_off + i2] * inv_rx;
            let kn = (kv[k_off + i2] + kv_bias[s_off + i2]) * inv_rk;
            local_dot += xn * kn * egate[s_off + i2];
            i2 += cdim;
        }
        let pdot = plane_sum(local_dot);
        if UNIT_POS_PLANE == 0u32 {
            sh_red[PLANE_POS as usize] = pdot;
        }
        sync_cube();
        let mut full_dot = 0.0f32;
        for p in 0..n_planes {
            full_dot += sh_red[p];
        }
        full_dot *= inv_sqrt_h;
        let mag = f32::sqrt(f32::max(f32::abs(full_dot), 1.0e-6_f32));
        let sgn = select(full_dot < 0.0f32, -1.0f32, 1.0f32);
        let gate = 1.0f32 / (1.0f32 + f32::exp(-(mag * sgn)));

        let mut i3 = tid;
        while i3 < h_u {
            streams[x_off + i3] += sh_sig[i3] * (gate + hc_scale[s_off + i3]);
            i3 += cdim;
        }
        sync_cube();
    }
}

/// Fused HY4 Engram gate + delta residual addition on GPU.
#[allow(clippy::too_many_arguments)]
pub fn hy4_engram_gate_delta_add(
    dev: &Device,
    streams: &mut GpuBuffer,
    kv: &GpuBuffer,
    kv_bias: &GpuBuffer,
    egate: &GpuBuffer,
    pre_gamma: &GpuBuffer,
    hc_scale: &GpuBuffer,
    valid: &GpuBuffer,
    batch: usize,
    hc: usize,
    h: usize,
    n_cols: usize,
) {
    assert!(
        h <= MAX_HY4_ENGRAM_H,
        "hy4_engram_gate_delta_add requires h <= {MAX_HY4_ENGRAM_H}, got {h}"
    );
    unsafe {
        hy4_engram_gate_delta_add_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(256),
            streams.as_arg(),
            kv.as_arg(),
            kv_bias.as_arg(),
            egate.as_arg(),
            pre_gamma.as_arg(),
            hc_scale.as_arg(),
            valid.as_arg(),
            hc as u32,
            h as u32,
            n_cols as u32,
        );
    }
    dev.record_launch();
}

/// Fused dual no-weight RMSNorm + horizontal pair interleave for `gpu_loop_control`:
/// writes `norm(cur[cur_off + t*h])` into `out_gcat[t*(2*h) .. +h]` and `norm(msg[msg_off + t*h])` into `+h..+2*h`.
#[cube(launch_unchecked)]
pub(super) fn fused_dual_rms_norm_interleave_kernel(
    cur: &[f32],
    msg: &[f32],
    out_gcat: &mut [f32],
    cur_off: u32,
    msg_off: u32,
    hidden: u32,
    eps: f32,
) {
    let t = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let h_u = hidden as usize;
    let in_cur = (cur_off as usize) + t * h_u;
    let in_msg = (msg_off as usize) + t * h_u;
    let out_base = t * 2usize * h_u;

    let mut sh_cur = Shared::<[f32]>::new_slice(MAX_PLANES);
    let mut sh_msg = Shared::<[f32]>::new_slice(MAX_PLANES);
    let n_planes = cdim / (PLANE_DIM as usize);

    let mut ss_cur = 0.0f32;
    let mut ss_msg = 0.0f32;
    let mut c = tid;
    while c < h_u {
        let vc = cur[in_cur + c];
        let vm = msg[in_msg + c];
        ss_cur += vc * vc;
        ss_msg += vm * vm;
        c += cdim;
    }
    let pc = plane_sum(ss_cur);
    let pm = plane_sum(ss_msg);
    if UNIT_POS_PLANE == 0u32 {
        sh_cur[PLANE_POS as usize] = pc;
        sh_msg[PLANE_POS as usize] = pm;
    }
    sync_cube();

    let mut tot_cur = 0.0f32;
    let mut tot_msg = 0.0f32;
    for p in 0..n_planes {
        tot_cur += sh_cur[p];
        tot_msg += sh_msg[p];
    }
    let inv_cur = 1.0f32 / f32::sqrt(tot_cur / f32::cast_from(hidden) + eps);
    let inv_msg = 1.0f32 / f32::sqrt(tot_msg / f32::cast_from(hidden) + eps);

    let mut c2 = tid;
    while c2 < h_u {
        out_gcat[out_base + c2] = cur[in_cur + c2] * inv_cur;
        out_gcat[out_base + h_u + c2] = msg[in_msg + c2] * inv_msg;
        c2 += cdim;
    }
}

/// Fused dual no-weight RMSNorm + horizontal pair concatenation (`[norm(cur), norm(msg)]`) with buffer offsets.
#[allow(clippy::too_many_arguments)]
pub fn fused_dual_rms_norm_interleave_offset(
    dev: &Device,
    cur: &GpuBuffer,
    cur_off: usize,
    msg: &GpuBuffer,
    msg_off: usize,
    out_gcat: &GpuBuffer,
    batch: usize,
    hidden: usize,
    eps: f32,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        fused_dual_rms_norm_interleave_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            cur.as_arg(),
            msg.as_arg(),
            out_gcat.as_arg(),
            cur_off as u32,
            msg_off as u32,
            hidden as u32,
            eps,
        );
    }
    dev.record_launch();
}

/// Fused dual no-weight RMSNorm + horizontal pair concatenation (`[norm(cur), norm(msg)]`).
pub fn fused_dual_rms_norm_interleave(
    dev: &Device,
    cur: &GpuBuffer,
    msg: &GpuBuffer,
    out_gcat: &GpuBuffer,
    batch: usize,
    hidden: usize,
    eps: f32,
) {
    fused_dual_rms_norm_interleave_offset(dev, cur, 0, msg, 0, out_gcat, batch, hidden, eps);
}

/// Fused dual no-weight RMSNorm + horizontal pair concatenation directly quantized to `Q8_1`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn fused_dual_rms_norm_interleave_q8_1_offset_kernel(
    cur: &[f32],
    msg: &[f32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    cur_off: u32,
    msg_off: u32,
    hidden: u32,
    eps: f32,
) {
    let t = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let h_u = hidden as usize;
    let in_cur = (cur_off as usize) + t * h_u;
    let in_msg = (msg_off as usize) + t * h_u;

    let mut sh_cur = Shared::<[f32]>::new_slice(MAX_PLANES);
    let mut sh_msg = Shared::<[f32]>::new_slice(MAX_PLANES);
    let n_planes = cdim / (PLANE_DIM as usize);

    let mut ss_cur = 0.0f32;
    let mut ss_msg = 0.0f32;
    let mut c = tid;
    while c < h_u {
        let vc = cur[in_cur + c];
        let vm = msg[in_msg + c];
        ss_cur += vc * vc;
        ss_msg += vm * vm;
        c += cdim;
    }
    let pc = plane_sum(ss_cur);
    let pm = plane_sum(ss_msg);
    if UNIT_POS_PLANE == 0u32 {
        sh_cur[PLANE_POS as usize] = pc;
        sh_msg[PLANE_POS as usize] = pm;
    }
    sync_cube();

    let mut tot_cur = 0.0f32;
    let mut tot_msg = 0.0f32;
    for p in 0..n_planes {
        tot_cur += sh_cur[p];
        tot_msg += sh_msg[p];
    }
    let inv_cur = 1.0f32 / f32::sqrt(tot_cur / f32::cast_from(hidden) + eps);
    let inv_msg = 1.0f32 / f32::sqrt(tot_msg / f32::cast_from(hidden) + eps);

    let blocks_per_row = (2usize * h_u) / 32usize;
    let n_iters = blocks_per_row.div_ceil(8usize);
    let blk_group = tid / 32usize;
    let blk_lane = tid % 32usize;
    let mut sh_vals = Shared::<[f32]>::new_slice(256usize);
    let mut sh_max = Shared::<[f32]>::new_slice(64usize);

    for it in 0..n_iters {
        let b = it * 8usize + blk_group;
        let active = b < blocks_per_row;
        let c_off = b * 32usize + blk_lane;
        sh_vals[tid] = if active {
            if c_off < h_u {
                cur[in_cur + c_off] * inv_cur
            } else {
                msg[in_msg + (c_off - h_u)] * inv_msg
            }
        } else {
            0.0f32
        };
        sync_cube();

        if blk_lane < 8usize {
            let base = blk_group * 32usize + blk_lane * 4usize;
            let m0 = f32::abs(sh_vals[base]);
            let m1 = f32::abs(sh_vals[base + 1usize]);
            let m2 = f32::abs(sh_vals[base + 2usize]);
            let m3 = f32::abs(sh_vals[base + 3usize]);
            sh_max[blk_group * 8usize + blk_lane] = f32::max(f32::max(m0, m1), f32::max(m2, m3));
        }
        sync_cube();

        if active && blk_lane < 8usize {
            let mbase = blk_group * 8usize;
            let mut amax = sh_max[mbase];
            #[unroll]
            for j in 1usize..8usize {
                amax = f32::max(amax, sh_max[mbase + j]);
            }
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            if blk_lane == 0usize {
                out_q8_scales[t * blocks_per_row + b] = d;
            }
            let base = blk_group * 32usize + blk_lane * 4usize;
            let q0 = i32::cast_from(f32::clamp(
                f32::round(sh_vals[base] * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let q1 = i32::cast_from(f32::clamp(
                f32::round(sh_vals[base + 1usize] * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let q2 = i32::cast_from(f32::clamp(
                f32::round(sh_vals[base + 2usize] * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let q3 = i32::cast_from(f32::clamp(
                f32::round(sh_vals[base + 3usize] * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            out_q8_qs[(t * blocks_per_row + b) * 8usize + blk_lane] = packed;
        }
        sync_cube();
    }
}

/// Fused dual no-weight RMSNorm + horizontal pair concatenation + `Q8_1` quantization with offsets.
#[allow(clippy::too_many_arguments)]
pub fn fused_dual_rms_norm_interleave_q8_1_offset(
    dev: &Device,
    cur: &GpuBuffer,
    cur_off: usize,
    msg: &GpuBuffer,
    msg_off: usize,
    out_q8_qs: &GpuBuffer,
    out_q8_scales: &GpuBuffer,
    batch: usize,
    hidden: usize,
    eps: f32,
) {
    assert!(
        (2 * hidden).is_multiple_of(32),
        "fused_dual_rms_norm_interleave_q8_1_offset requires (2*hidden) % 32 == 0"
    );
    unsafe {
        fused_dual_rms_norm_interleave_q8_1_offset_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(256),
            cur.as_arg(),
            msg.as_arg(),
            out_q8_qs.as_arg(),
            out_q8_scales.as_arg(),
            cur_off as u32,
            msg_off as u32,
            hidden as u32,
            eps,
        );
    }
    dev.record_launch();
}
