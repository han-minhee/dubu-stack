use cubecl::prelude::*;

use crate::backend::{GpuBuffer, UmaDevice};

/// Mean-pool completed blocks of raw indexer keys `[compress_ratio, idx_dim]` into
/// pooled indexer blocks `ik_pool [block_idx, idx_dim]`.
#[cube(launch_unchecked)]
fn qsa_pool_keys_kernel(
    ik_raw: &[f32],
    ik_pool: &mut [f32],
    start_block: u32,
    n_new_blocks: u32,
    compress_ratio: u32,
    idx_dim: u32,
) {
    let b = CUBE_POS_X as usize;
    let d = UNIT_POS_X as usize;
    let dim = idx_dim as usize;
    let ratio = compress_ratio as usize;
    let cdim = CUBE_DIM_X as usize;
    let blk = (start_block as usize) + b;

    let mut i = d;
    while i < dim {
        let mut acc = 0.0f32;
        for r in 0..ratio {
            let pos = blk * ratio + r;
            acc += ik_raw[pos * dim + i];
        }
        if (b as u32) < n_new_blocks {
            ik_pool[blk * dim + i] = acc / f32::cast_from(compress_ratio);
        }
        i += cdim;
    }
}

/// Plane-parallel Qwen 4 QSA Indexer Score (`llama.cpp-uma` fused indexer reduction pattern):
/// Each plane reduces `dot(iq[t, h], ik_pool[p])` across `idx_dim` using `plane_sum`.
#[cube(launch_unchecked)]
fn qsa_score_blocks_kernel(
    iq: &[f32],
    ik_pool: &[f32],
    scores_out: &mut [f32],
    pos_start: u32,
    n_idx_heads: u32,
    idx_dim: u32,
    n_pools: u32,
    compress_ratio: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let t = CUBE_POS_X as usize;
    let p = (CUBE_POS_Y * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let pdim = PLANE_DIM as usize;
    let np = n_pools as usize;
    let nh = n_idx_heads as usize;
    let dim = idx_dim as usize;
    let ratio = compress_ratio as usize;
    let pos_q = (pos_start as usize) + t;
    let inv_sqrt_d = 1.0f32 / f32::sqrt(f32::cast_from(idx_dim));

    if p < np {
        let block_end = (p + 1usize) * ratio - 1usize;
        if block_end <= pos_q {
            let k_off = p * dim;
            let mut sum_h = 0.0f32;
            for h in 0..nh {
                let q_off = (t * nh + h) * dim;
                let mut local_dot = 0.0f32;
                let mut d = lane;
                while d < dim {
                    local_dot += iq[q_off + d] * ik_pool[k_off + d];
                    d += pdim;
                }
                let dot = plane_sum(local_dot);
                sum_h += f32::max(dot, 0.0f32);
            }
            if UNIT_POS_PLANE == 0u32 {
                scores_out[t * np + p] = sum_h * inv_sqrt_d;
            }
        } else if UNIT_POS_PLANE == 0u32 {
            scores_out[t * np + p] = f32::new(-1.0e30_f32);
        }
    }
}

/// DeepSeek V4.1 CSA2 token compression across blocks of `ratio` tokens:
/// `weights = softmax(gate_logits[blk, 0..ratio])`, `comp_out[blk] = sum_r weights[r] * raw[blk*ratio + r]`.
#[cube(launch_unchecked)]
fn csa2_compress_block_kernel(
    raw_vecs: &[f32],
    gate_logits: &[f32],
    comp_out: &mut [f32],
    start_block: u32,
    n_new_blocks: u32,
    ratio: u32,
    vec_dim: u32,
) {
    let b = CUBE_POS_X as usize;
    let d = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let r_u = ratio as usize;
    let vdim = vec_dim as usize;
    if (b as u32) < n_new_blocks {
        let blk = (start_block as usize) + b;
        let g_base = blk * r_u;
        let mut mx = f32::new(-1.0e30_f32);
        for r in 0..r_u {
            mx = f32::max(mx, gate_logits[g_base + r]);
        }
        let mut w_sum = 0.0f32;
        for r in 0..r_u {
            w_sum += f32::exp(gate_logits[g_base + r] - mx);
        }

        let mut i = d;
        while i < vdim {
            let mut acc = 0.0f32;
            for r in 0..r_u {
                let w = f32::exp(gate_logits[g_base + r] - mx) / w_sum;
                acc += w * raw_vecs[(g_base + r) * vdim + i];
            }
            comp_out[blk * vdim + i] = acc;
            i += cdim;
        }
    }
}

/// Plane-parallel DeepSeek V4.1 CSA2 Lightning Indexer Score over compressed keys:
/// `scores[t, c] = sum_{h=0..n_idx_heads} head_w[t, h] * max(0, dot(iq[t, h], ik_comp[c]))`.
#[cube(launch_unchecked)]
#[allow(clippy::implicit_saturating_sub)]
fn csa2_lightning_score_kernel(
    iq: &[f32],
    ik_comp: &[f32],
    head_weights: &[f32],
    scores_out: &mut [f32],
    pos_start: u32,
    n_idx_heads: u32,
    idx_dim: u32,
    n_comp: u32,
    compress_ratio: u32,
    local_window: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let t = CUBE_POS_X as usize;
    let c = (CUBE_POS_Y * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let pdim = PLANE_DIM as usize;
    let nc = n_comp as usize;
    let nh = n_idx_heads as usize;
    let dim = idx_dim as usize;
    let ratio = compress_ratio as usize;
    let lw = local_window as usize;
    let pos_q = (pos_start as usize) + t;

    if c < nc {
        let block_end = (c + 1usize) * ratio - 1usize;
        let visible_limit = if pos_q >= lw { pos_q - lw } else { 0usize };
        if pos_q >= lw && block_end <= visible_limit {
            let k_off = c * dim;
            let mut sum_h = 0.0f32;
            for h in 0..nh {
                let q_off = (t * nh + h) * dim;
                let mut local_dot = 0.0f32;
                let mut d = lane;
                while d < dim {
                    local_dot += iq[q_off + d] * ik_comp[k_off + d];
                    d += pdim;
                }
                let dot = plane_sum(local_dot);
                sum_h += head_weights[t * nh + h] * f32::max(dot, 0.0f32);
            }
            if UNIT_POS_PLANE == 0u32 {
                scores_out[t * nc + c] = sum_h;
            }
        } else if UNIT_POS_PLANE == 0u32 {
            scores_out[t * nc + c] = f32::new(-1.0e30_f32);
        }
    }
}

/// MiniMax M3.1 MSA Indexer:
/// For each `(t, kh, b)`: computes `max_{p in block b, p <= pos_q} dot(iq[t, kh], ik_cache[p])`;
/// pins newest `local_blocks` by adding `+1e30`.
#[cube(launch_unchecked)]
fn msa_score_blocks_kernel(
    iq: &[f32],
    ik_cache: &[f32],
    scores_out: &mut [f32],
    pos_start: u32,
    n_kv_heads: u32,
    idx_dim: u32,
    block_size: u32,
    n_blocks: u32,
    local_blocks: u32,
) {
    let t = CUBE_POS_X as usize;
    let kh = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let nkv = n_kv_heads as usize;
    let dim = idx_dim as usize;
    let bs = block_size as usize;
    let nb = n_blocks as usize;
    let pos_q = (pos_start as usize) + t;
    let q_blk = pos_q / bs;

    let mut b = tid;
    while b < nb {
        let p_start = b * bs;
        let out_idx = (t * nkv + kh) * nb + b;
        if p_start > pos_q {
            scores_out[out_idx] = f32::new(-1.0e30_f32);
        } else if q_blk - b < (local_blocks as usize) {
            scores_out[out_idx] = 1.0e30_f32;
        } else {
            let mut p_end = p_start + bs;
            if p_end > pos_q + 1usize {
                p_end = pos_q + 1usize;
            }
            let q_off = (t * nkv + kh) * dim;
            let mut mx = f32::new(-1.0e30_f32);
            for p in p_start..p_end {
                let k_off = p * dim;
                let mut dot = 0.0f32;
                for d in 0..dim {
                    dot += iq[q_off + d] * ik_cache[k_off + d];
                }
                mx = f32::max(mx, dot);
            }
            scores_out[out_idx] = mx;
        }
        b += cdim;
    }
}

pub fn qsa_pool_keys(
    dev: &UmaDevice,
    ik_raw: &GpuBuffer,
    ik_pool: &GpuBuffer,
    start_block: usize,
    n_new_blocks: usize,
    compress_ratio: usize,
    idx_dim: usize,
) {
    if n_new_blocks == 0 {
        return;
    }
    let cube_dim = (idx_dim as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        qsa_pool_keys_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_new_blocks as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            ik_raw.as_arg(),
            ik_pool.as_arg(),
            start_block as u32,
            n_new_blocks as u32,
            compress_ratio as u32,
            idx_dim as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn qsa_score_blocks(
    dev: &UmaDevice,
    iq: &GpuBuffer,
    ik_pool: &GpuBuffer,
    scores_out: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_idx_heads: usize,
    idx_dim: usize,
    n_pools: usize,
    compress_ratio: usize,
) {
    if n_pools == 0 {
        return;
    }
    let cube_dim = dev.cube_dim_1d(128);
    let planes_per_cube = (cube_dim / dev.profile.plane_dim).max(1);
    let y_cubes = (n_pools as u32).div_ceil(planes_per_cube);
    unsafe {
        qsa_score_blocks_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, y_cubes, 1),
            CubeDim::new_1d(cube_dim),
            iq.as_arg(),
            ik_pool.as_arg(),
            scores_out.as_arg(),
            pos_start as u32,
            n_idx_heads as u32,
            idx_dim as u32,
            n_pools as u32,
            compress_ratio as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn csa2_compress_block(
    dev: &UmaDevice,
    raw_vecs: &GpuBuffer,
    gate_logits: &GpuBuffer,
    comp_out: &GpuBuffer,
    start_block: usize,
    n_new_blocks: usize,
    ratio: usize,
    vec_dim: usize,
) {
    if n_new_blocks == 0 {
        return;
    }
    let cube_dim = (vec_dim as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        csa2_compress_block_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_new_blocks as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            raw_vecs.as_arg(),
            gate_logits.as_arg(),
            comp_out.as_arg(),
            start_block as u32,
            n_new_blocks as u32,
            ratio as u32,
            vec_dim as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn csa2_lightning_score(
    dev: &UmaDevice,
    iq: &GpuBuffer,
    ik_comp: &GpuBuffer,
    head_weights: &GpuBuffer,
    scores_out: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_idx_heads: usize,
    idx_dim: usize,
    n_comp: usize,
    compress_ratio: usize,
    local_window: usize,
) {
    if n_comp == 0 {
        return;
    }
    let cube_dim = dev.cube_dim_1d(128);
    let planes_per_cube = (cube_dim / dev.profile.plane_dim).max(1);
    let y_cubes = (n_comp as u32).div_ceil(planes_per_cube);
    unsafe {
        csa2_lightning_score_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, y_cubes, 1),
            CubeDim::new_1d(cube_dim),
            iq.as_arg(),
            ik_comp.as_arg(),
            head_weights.as_arg(),
            scores_out.as_arg(),
            pos_start as u32,
            n_idx_heads as u32,
            idx_dim as u32,
            n_comp as u32,
            compress_ratio as u32,
            local_window as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn msa_score_blocks(
    dev: &UmaDevice,
    iq: &GpuBuffer,
    ik_cache: &GpuBuffer,
    scores_out: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_kv_heads: usize,
    idx_dim: usize,
    block_size: usize,
    n_blocks: usize,
    local_blocks: usize,
) {
    if n_blocks == 0 {
        return;
    }
    let cube_dim = (n_blocks as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        msa_score_blocks_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_kv_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            iq.as_arg(),
            ik_cache.as_arg(),
            scores_out.as_arg(),
            pos_start as u32,
            n_kv_heads as u32,
            idx_dim as u32,
            block_size as u32,
            n_blocks as u32,
            local_blocks as u32,
        );
    }
    dev.record_launch();
}

/// Helper: select top-k indices descending from `scores` (only considering entries `> -1e20`).
pub fn select_top_k_indices(scores: &[f32], k: usize) -> Vec<usize> {
    let mut valid: Vec<(usize, f32)> = scores
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, v)| v > -1.0e20)
        .collect();
    valid.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    valid.truncate(k);
    valid.sort_by_key(|&(idx, _)| idx);
    valid.into_iter().map(|(idx, _)| idx).collect()
}
