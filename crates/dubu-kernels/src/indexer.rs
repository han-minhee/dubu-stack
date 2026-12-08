use cubecl::prelude::*;

use crate::backend::{GpuBuffer, UmaDevice};
use crate::uma_quant_kernels::unpack_ue5m3;

const MAX_QSA_IDX_DIM: usize = 512;
const MAX_PLANES: usize = 32;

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

/// Fused QSA indexer pool + optional RMSNorm + RoPE across `n_new_blocks` new blocks:
/// computes mean-pool over `compress_ratio` raw tokens per block, optional RMSNorm (`norm_w`),
/// and standard/NeoX RoPE at `pos = blk * compress_ratio`, writing directly into `ik_pool`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn qsa_pool_norm_rope_keys_kernel(
    ik_raw: &[f32],
    norm_w: &[f32],
    ik_pool: &mut [f32],
    start_block: u32,
    compress_ratio: u32,
    idx_dim: u32,
    rot_dim: u32,
    theta: f32,
    eps: f32,
    #[comptime] has_norm: bool,
    #[comptime] neox: bool,
) {
    let blk = (start_block as usize) + (CUBE_POS_X as usize);
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let dim = idx_dim as usize;
    let ratio = compress_ratio as usize;
    let inv_ratio = 1.0f32 / f32::cast_from(compress_ratio);

    let mut sh = Shared::<[f32]>::new_slice(MAX_QSA_IDX_DIM);
    let mut sh_ss = Shared::<[f32]>::new_slice(MAX_PLANES);

    let mut local_ss = 0.0f32;
    let mut i = tid;
    while i < dim {
        let mut acc = 0.0f32;
        for r in 0..ratio {
            let pos = blk * ratio + r;
            acc += ik_raw[pos * dim + i];
        }
        let mean = acc * inv_ratio;
        sh[i] = mean;
        local_ss += mean * mean;
        i += cdim;
    }

    if has_norm {
        let plane_ss = plane_sum(local_ss);
        if UNIT_POS_PLANE == 0u32 {
            sh_ss[PLANE_POS as usize] = plane_ss;
        }
        sync_cube();

        let n_planes = cdim / (PLANE_DIM as usize);
        let mut total_ss = 0.0f32;
        for p in 0..n_planes {
            total_ss += sh_ss[p];
        }
        let inv_rms = 1.0f32 / f32::sqrt(total_ss / f32::cast_from(idx_dim) + eps);
        let mut j = tid;
        while j < dim {
            sh[j] = sh[j] * inv_rms * norm_w[j];
            j += cdim;
        }
    }
    sync_cube();

    let pos = (blk * ratio) as u32;
    let rdim = rot_dim as usize;
    let half_r = rdim / 2usize;
    let mut d = tid;
    while d < dim {
        let val = sh[d];
        let out = if d < rdim {
            let pair_idx = if neox {
                select(d < half_r, d, d - half_r)
            } else {
                d / 2usize
            };
            let inv_freq = f32::powf(
                theta,
                -2.0f32 * f32::cast_from(pair_idx as u32) / f32::cast_from(rot_dim),
            );
            let angle = f32::cast_from(pos) * inv_freq;
            let cos_a = f32::cos(angle);
            let sin_a = f32::sin(angle);
            let partner_d = if neox {
                select(d < half_r, d + half_r, d - half_r)
            } else {
                select((d % 2usize) == 0usize, d + 1usize, d - 1usize)
            };
            let is_first = if neox {
                d < half_r
            } else {
                (d % 2usize) == 0usize
            };
            let vp = sh[partner_d];
            select(is_first, val * cos_a - vp * sin_a, vp * sin_a + val * cos_a)
        } else {
            val
        };
        ik_pool[blk * dim + d] = out;
        d += cdim;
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

/// MiniMax M3.1 MSA Indexer (Wave32/block-distributed):
/// Grid `(n_blocks, n_kv_heads, batch)`, `CubeDim(128)`.
/// Each workgroup cooperatively scores one MSA block `[p_start..p_end)` across its planes:
/// `max_{p in block b, p <= pos_q} dot(iq[t, kh], ik_cache[p])`, pinning newest `local_blocks` to `+1e30`.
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
    let blk = CUBE_POS_X as usize;
    let kh = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let tid = UNIT_POS_X as usize;
    let p_pos = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let pdim = PLANE_DIM as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let nkv = n_kv_heads as usize;
    let dim = idx_dim as usize;
    let bs = block_size as usize;
    let nb = n_blocks as usize;
    let pos_q = (pos_start as usize) + t;
    let q_blk = pos_q / bs;
    let p_start = blk * bs;
    let out_idx = (t * nkv + kh) * nb + blk;

    if p_start > pos_q {
        if tid == 0usize {
            scores_out[out_idx] = f32::new(-1.0e30_f32);
        }
    } else if q_blk - blk < (local_blocks as usize) {
        if tid == 0usize {
            scores_out[out_idx] = 1.0e30_f32;
        }
    } else {
        let mut sh_q = Shared::<[f32]>::new_slice(256usize);
        let q_off = (t * nkv + kh) * dim;
        let mut qi = tid;
        while qi < dim {
            sh_q[qi] = iq[q_off + qi];
            qi += CUBE_DIM_X as usize;
        }
        sync_cube();

        let p_end = (p_start + bs).min(pos_q + 1usize);
        let mut local_mx = f32::new(-1.0e30_f32);
        let mut p = p_start + p_pos;
        while p < p_end {
            let k_off = p * dim;
            let mut dot = 0.0f32;
            let mut d = lane;
            while d < dim {
                dot += sh_q[d] * ik_cache[k_off + d];
                d += pdim;
            }
            let full_dot = plane_sum(dot);
            local_mx = f32::max(local_mx, full_dot);
            p += n_planes;
        }

        let mut sh_mx = Shared::<[f32]>::new_slice(MAX_PLANES);
        if UNIT_POS_PLANE == 0u32 {
            sh_mx[p_pos] = local_mx;
        }
        sync_cube();

        if tid == 0usize {
            let mut best = f32::new(-1.0e30_f32);
            for pl in 0..n_planes {
                best = f32::max(best, sh_mx[pl]);
            }
            scores_out[out_idx] = best;
        }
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
pub fn qsa_pool_norm_rope_keys(
    dev: &UmaDevice,
    ik_raw: &GpuBuffer,
    norm_w: Option<&GpuBuffer>,
    ik_pool: &GpuBuffer,
    start_block: usize,
    n_new_blocks: usize,
    compress_ratio: usize,
    idx_dim: usize,
    rot_dim: usize,
    theta: f32,
    eps: f32,
    neox: bool,
) {
    if n_new_blocks == 0 {
        return;
    }
    assert!(
        idx_dim <= MAX_QSA_IDX_DIM,
        "qsa_pool_norm_rope_keys idx_dim={idx_dim} exceeds MAX_QSA_IDX_DIM={MAX_QSA_IDX_DIM}"
    );
    let p = dev.profile.plane_dim.max(1);
    let desired = (idx_dim as u32).clamp(p, 256);
    let cube_dim = desired.div_ceil(p) * p;
    let cube_dim = cube_dim.clamp(p, 256);
    let has_norm = norm_w.is_some();
    let nw = norm_w.unwrap_or(ik_raw);
    unsafe {
        qsa_pool_norm_rope_keys_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_new_blocks as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            ik_raw.as_arg(),
            nw.as_arg(),
            ik_pool.as_arg(),
            start_block as u32,
            compress_ratio as u32,
            idx_dim as u32,
            rot_dim as u32,
            theta,
            eps,
            has_norm,
            neox,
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
    debug_assert!(
        idx_dim <= 256,
        "msa_score_blocks idx_dim={idx_dim} exceeds shared buffer 256"
    );
    let cube_dim = dev.cube_dim_1d(128);
    unsafe {
        msa_score_blocks_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_blocks as u32, n_kv_heads as u32, batch as u32),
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

/// Score MSA blocks directly against paged `IK_Q4_H` cache (`iq_rot` has already been FWHT-32 rotated).
/// Supports TP head slicing (`iq_head_offset` selects rank-local indexer Q heads).
/// Grid `(n_msa_blocks, n_local_kv_heads, batch)`, `CubeDim(128)` for 1M-context CU saturation.
#[cube(launch_unchecked)]
fn msa_score_blocks_q4h_kernel(
    iq_rot: &[f32],
    block_table: &[u32],
    ik_q4h_cache: &[u32],
    scores_out: &mut [f32],
    pos_start: u32,
    n_iq_heads_total: u32,
    iq_head_offset: u32,
    n_local_kv_heads: u32,
    idx_dim: u32,
    kv_block_size: u32,
    ik_row_stride_u32: u32,
    msa_block_size: u32,
    n_msa_blocks: u32,
    local_blocks: u32,
) {
    let blk = CUBE_POS_X as usize;
    let kh = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let tid = UNIT_POS_X as usize;
    let p_pos = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let pdim = PLANE_DIM as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let n_iq_tot = n_iq_heads_total as usize;
    let nkv = n_local_kv_heads as usize;
    let dim = idx_dim as usize;
    let n_sub = dim / 32usize;
    let scale_words = n_sub.div_ceil(4usize);
    let msa_bs = msa_block_size as usize;
    let kv_bs = kv_block_size as usize;
    let nb = n_msa_blocks as usize;
    let pos_q = (pos_start as usize) + t;
    let q_blk = pos_q / msa_bs;
    let p_start = blk * msa_bs;
    let out_idx = (t * nkv + kh) * nb + blk;

    if p_start > pos_q {
        if tid == 0usize {
            scores_out[out_idx] = f32::new(-1.0e30_f32);
        }
    } else if q_blk - blk < (local_blocks as usize) {
        if tid == 0usize {
            scores_out[out_idx] = 1.0e30_f32;
        }
    } else {
        let mut sh_q = Shared::<[f32]>::new_slice(256usize);
        let global_kh = (iq_head_offset as usize) + kh;
        let q_off = (t * n_iq_tot + global_kh) * dim;
        let mut qi = tid;
        while qi < dim {
            sh_q[qi] = iq_rot[q_off + qi];
            qi += CUBE_DIM_X as usize;
        }
        sync_cube();

        let p_end = (p_start + msa_bs).min(pos_q + 1usize);
        let mut local_mx = f32::new(-1.0e30_f32);
        let mut p = p_start + p_pos;
        while p < p_end {
            let phys_blk = block_table[p / kv_bs] as usize;
            let slot = p % kv_bs;
            let row_base = (phys_blk * kv_bs + slot) * (ik_row_stride_u32 as usize);
            let mut dot = 0.0f32;
            let mut d = lane;
            while d < dim {
                let sub = d / 32usize;
                let in_blk = d % 32usize;
                let s_word = ik_q4h_cache[row_base + sub / 4usize];
                let sc = unpack_ue5m3(s_word >> (((sub % 4usize) * 8usize) as u32));
                let byte_idx = in_blk % 16usize;
                let qw = ik_q4h_cache[row_base + scale_words + sub * 4usize + byte_idx / 4usize];
                let byte = (qw >> (((byte_idx % 4usize) * 8usize) as u32)) & 0xFFu32;
                let nib = select(in_blk < 16usize, byte & 0x0Fu32, byte >> 4u32);
                dot += sc * (f32::cast_from(nib) - 8.0f32) * sh_q[d];
                d += pdim;
            }
            let full_dot = plane_sum(dot);
            local_mx = f32::max(local_mx, full_dot);
            p += n_planes;
        }

        let mut sh_mx = Shared::<[f32]>::new_slice(MAX_PLANES);
        if UNIT_POS_PLANE == 0u32 {
            sh_mx[p_pos] = local_mx;
        }
        sync_cube();

        if tid == 0usize {
            let mut best = f32::new(-1.0e30_f32);
            for pl in 0..n_planes {
                best = f32::max(best, sh_mx[pl]);
            }
            scores_out[out_idx] = best;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn msa_score_blocks_q4h(
    dev: &UmaDevice,
    iq_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    ik_q4h_cache: &GpuBuffer,
    scores_out: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_iq_heads_total: usize,
    iq_head_offset: usize,
    n_local_kv_heads: usize,
    idx_dim: usize,
    kv_block_size: usize,
    ik_row_stride_u32: usize,
    msa_block_size: usize,
    n_msa_blocks: usize,
    local_blocks: usize,
) {
    if n_msa_blocks == 0 {
        return;
    }
    debug_assert!(
        idx_dim <= 256,
        "msa_score_blocks_q4h idx_dim={idx_dim} exceeds shared buffer 256"
    );
    let cube_dim = dev.cube_dim_1d(128);
    unsafe {
        msa_score_blocks_q4h_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_msa_blocks as u32, n_local_kv_heads as u32, batch as u32),
            CubeDim::new_1d(cube_dim),
            iq_rot.as_arg(),
            block_table.as_arg(),
            ik_q4h_cache.as_arg(),
            scores_out.as_arg(),
            pos_start as u32,
            n_iq_heads_total as u32,
            iq_head_offset as u32,
            n_local_kv_heads as u32,
            idx_dim as u32,
            kv_block_size as u32,
            ik_row_stride_u32 as u32,
            msa_block_size as u32,
            n_msa_blocks as u32,
            local_blocks as u32,
        );
    }
    dev.record_launch();
}

/// Hierarchical MSA Top-K Stage 1: reduces 256-block chunks into `k_sel` candidates per chunk cleanly in registers.
#[cube(launch_unchecked)]
fn msa_topk_stage1_kernel(
    scores: &[f32],
    stage_vals: &mut [f32],
    stage_idxs: &mut [u32],
    n_kv_heads: u32,
    n_blocks: u32,
    k_sel: u32,
) {
    let chunk = CUBE_POS_X as usize;
    let kh = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let n_chunks = CUBE_COUNT_X as usize;
    let nkv = n_kv_heads as usize;
    let nb = n_blocks as usize;
    let ku = k_sel as usize;
    let row_off = (t * nkv + kh) * nb;
    let b_idx = chunk * cdim + tid;

    let mut my_v = if b_idx < nb {
        scores[row_off + b_idx]
    } else {
        f32::new(-1.0e30_f32)
    };
    let my_real_i = if b_idx < nb {
        b_idx as u32
    } else {
        0xFFFF_FFFFu32
    };

    let mut sh_val = Shared::<[f32]>::new_slice(256usize);
    let mut sh_idx = Shared::<[u32]>::new_slice(256usize);
    let mut sh_tid = Shared::<[u32]>::new_slice(256usize);

    let out_base = ((t * nkv + kh) * n_chunks + chunk) * ku;
    for slot in 0..ku {
        sh_val[tid] = my_v;
        sh_idx[tid] = my_real_i;
        sh_tid[tid] = tid as u32;
        sync_cube();

        let mut stride = cdim / 2usize;
        while stride > 0usize {
            if tid < stride {
                let rv = sh_val[tid + stride];
                let lv = sh_val[tid];
                let ri = sh_idx[tid + stride];
                let li = sh_idx[tid];
                if rv > lv || (rv == lv && ri < li) {
                    sh_val[tid] = rv;
                    sh_idx[tid] = ri;
                    sh_tid[tid] = sh_tid[tid + stride];
                }
            }
            sync_cube();
            stride /= 2usize;
        }

        let win_v = sh_val[0usize];
        let win_i = sh_idx[0usize];
        let win_t = sh_tid[0usize] as usize;
        if tid == 0usize {
            if win_v > f32::new(-1.0e20_f32) {
                stage_vals[out_base + slot] = win_v;
                stage_idxs[out_base + slot] = win_i;
            } else {
                stage_vals[out_base + slot] = f32::new(-1.0e30_f32);
                stage_idxs[out_base + slot] = 0xFFFF_FFFFu32;
            }
        }
        if tid == win_t {
            my_v = f32::new(-1.0e30_f32);
        }
        sync_cube();
    }
}

/// Hierarchical MSA Top-K Stage 2: selects final top `k_sel` block indices from `n_cand` candidates.
#[cube(launch_unchecked)]
fn msa_topk_stage2_kernel(
    stage_vals: &mut [f32],
    stage_idxs: &[u32],
    sel_blocks: &mut [u32],
    n_kv_heads: u32,
    n_cand: u32,
    k_sel: u32,
) {
    let t = CUBE_POS_X as usize;
    let kh = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let nkv = n_kv_heads as usize;
    let nc = n_cand as usize;
    let ku = k_sel as usize;
    let row_off = (t * nkv + kh) * nc;
    let out_off = (t * nkv + kh) * ku;

    let mut sh_val = Shared::<[f32]>::new_slice(256usize);
    let mut sh_idx = Shared::<[u32]>::new_slice(256usize);
    let mut sh_cpos = Shared::<[u32]>::new_slice(256usize);

    for slot in 0..ku {
        let mut best_v = f32::new(-1.0e20_f32);
        let mut best_i = 0xFFFF_FFFFu32;
        let mut best_c = 0xFFFF_FFFFu32;
        let mut c = tid;
        while c < nc {
            let v = stage_vals[row_off + c];
            let bi = stage_idxs[row_off + c];
            if bi != 0xFFFF_FFFFu32 && (v > best_v || (v == best_v && bi < best_i)) {
                best_v = v;
                best_i = bi;
                best_c = c as u32;
            }
            c += cdim;
        }
        sh_val[tid] = best_v;
        sh_idx[tid] = best_i;
        sh_cpos[tid] = best_c;
        sync_cube();

        let mut stride = cdim / 2usize;
        while stride > 0usize {
            if tid < stride {
                let rv = sh_val[tid + stride];
                let lv = sh_val[tid];
                let ri = sh_idx[tid + stride];
                let li = sh_idx[tid];
                if rv > lv || (rv == lv && ri < li) {
                    sh_val[tid] = rv;
                    sh_idx[tid] = ri;
                    sh_cpos[tid] = sh_cpos[tid + stride];
                }
            }
            sync_cube();
            stride /= 2usize;
        }

        if tid == 0usize {
            let win_i = sh_idx[0usize];
            let win_c = sh_cpos[0usize];
            sel_blocks[out_off + slot] = win_i;
            if win_c != 0xFFFF_FFFFu32 {
                stage_vals[row_off + (win_c as usize)] = f32::new(-1.0e30_f32);
            }
        }
        sync_cube();
    }
}

/// Expands GPU-selected `[batch, n_kv_heads, k_sel]` MSA block IDs into `(sel_pos, sel_cnt)` on GPU
/// for the legacy paged KV path (zero CPU readback).
#[cube(launch_unchecked)]
fn msa_expand_topk_blocks_to_pos_kernel(
    sel_blocks: &[u32],
    sel_pos: &mut [u32],
    sel_cnt: &mut [u32],
    pos_start: u32,
    n_kv_heads: u32,
    msa_block_size: u32,
    k_sel: u32,
    max_sel: u32,
) {
    let t = CUBE_POS_X as usize;
    let kh = CUBE_POS_Y as usize;
    if UNIT_POS_X != 0u32 {
        terminate!();
    }
    let nkv = n_kv_heads as usize;
    let ku = k_sel as usize;
    let bs = msa_block_size as usize;
    let ms = max_sel as usize;
    let pos_q = (pos_start as usize) + t;
    let bh = t * nkv + kh;
    let in_off = bh * ku;
    let out_off = bh * ms;

    let mut cnt = 0usize;
    for s in 0..ku {
        let blk = sel_blocks[in_off + s];
        if blk != 0xFFFF_FFFFu32 {
            let p0 = (blk as usize) * bs;
            let p1 = (p0 + bs).min(pos_q + 1usize);
            for p in p0..p1 {
                if cnt < ms {
                    sel_pos[out_off + cnt] = p as u32;
                    cnt += 1usize;
                }
            }
        }
    }
    sel_cnt[bh] = cnt as u32;
}

/// 100% GPU top-K MSA block selector (`[batch, n_kv_heads, n_blocks] -> [batch, n_kv_heads, k_sel]` `u32`).
/// Masked entries (`<= -1e20`) emit `0xFFFF_FFFF` so sparse attention skips them without CPU readback.
#[cube(launch_unchecked)]
fn msa_topk_blocks_gpu_kernel(
    scores: &mut [f32],
    sel_blocks: &mut [u32],
    n_kv_heads: u32,
    n_blocks: u32,
    k_sel: u32,
) {
    let t = CUBE_POS_X as usize;
    let kh = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let nkv = n_kv_heads as usize;
    let nb = n_blocks as usize;
    let ku = k_sel as usize;
    let row_off = (t * nkv + kh) * nb;
    let out_off = (t * nkv + kh) * ku;

    let mut sh_val = Shared::<[f32]>::new_slice(256usize);
    let mut sh_idx = Shared::<[u32]>::new_slice(256usize);

    for slot in 0..ku {
        let mut best_v = f32::new(-1.0e20_f32);
        let mut best_i = 0xFFFF_FFFFu32;
        let mut b = tid;
        while b < nb {
            let v = scores[row_off + b];
            let bi = b as u32;
            if v > best_v || (v == best_v && bi < best_i) {
                best_v = v;
                best_i = bi;
            }
            b += cdim;
        }
        sh_val[tid] = best_v;
        sh_idx[tid] = best_i;
        sync_cube();

        let mut stride = cdim / 2usize;
        while stride > 0usize {
            if tid < stride {
                let rv = sh_val[tid + stride];
                let lv = sh_val[tid];
                let ri = sh_idx[tid + stride];
                let li = sh_idx[tid];
                if rv > lv || (rv == lv && ri < li) {
                    sh_val[tid] = rv;
                    sh_idx[tid] = ri;
                }
            }
            sync_cube();
            stride /= 2usize;
        }

        if tid == 0usize {
            let win_i = sh_idx[0];
            sel_blocks[out_off + slot] = win_i;
            if win_i != 0xFFFF_FFFFu32 {
                scores[row_off + (win_i as usize)] = f32::new(-1.0e30_f32);
            }
        }
        sync_cube();
    }
}

/// 100% GPU Qwen4 QSA top-K block selector + causal tail expansion:
/// selects top `n_top_pools` from `scores[t * n_pools .. (t+1) * n_pools]` (modifying `scores` in-place),
/// expands each chosen pool `p` to `p*ratio..min(p*ratio+ratio, pos_q+1)`, appends tail `n_pools*ratio..=pos_q`,
/// and writes `(sel_pos, sel_cnt)`. Eliminates per-layer GPU->CPU syncs.
#[cube(launch_unchecked)]
fn qsa_select_topk_blocks_kernel(
    scores: &mut [f32],
    sel_pos: &mut [u32],
    sel_cnt: &mut [u32],
    start_pos: u32,
    n_pools: u32,
    n_top_pools: u32,
    ratio: u32,
    max_sel: u32,
) {
    let t = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let np = n_pools as usize;
    let n_top = n_top_pools as usize;
    let rat = ratio as usize;
    let ms = max_sel as usize;
    let pos_q = (start_pos as usize) + t;
    let tail_start = np * rat;
    let row_off = t * np;
    let out_off = t * ms;

    let mut sh_val = Shared::<[f32]>::new_slice(256usize);
    let mut sh_idx = Shared::<[u32]>::new_slice(256usize);
    let mut sh_cnt = Shared::<[u32]>::new_slice(1usize);
    if tid == 0usize {
        sh_cnt[0usize] = 0u32;
    }
    sync_cube();

    if np > 0usize {
        for _slot in 0..n_top {
            let mut best_v = f32::new(-1.0e20_f32);
            let mut best_i = 0xFFFF_FFFFu32;
            let mut p = tid;
            while p < np {
                let v = scores[row_off + p];
                let pi = p as u32;
                if v > best_v || (v == best_v && pi < best_i) {
                    best_v = v;
                    best_i = pi;
                }
                p += cdim;
            }
            sh_val[tid] = best_v;
            sh_idx[tid] = best_i;
            sync_cube();

            let mut stride = cdim / 2usize;
            while stride > 0usize {
                if tid < stride {
                    let rv = sh_val[tid + stride];
                    let lv = sh_val[tid];
                    let ri = sh_idx[tid + stride];
                    let li = sh_idx[tid];
                    if rv > lv || (rv == lv && ri < li) {
                        sh_val[tid] = rv;
                        sh_idx[tid] = ri;
                    }
                }
                sync_cube();
                stride /= 2usize;
            }

            if tid == 0usize {
                let win_p = sh_idx[0usize];
                if win_p != 0xFFFF_FFFFu32 {
                    scores[row_off + (win_p as usize)] = f32::new(-1.0e30_f32);
                    let mut cnt = sh_cnt[0usize] as usize;
                    let base_pos = (win_p as usize) * rat;
                    for r in 0..rat {
                        let p_idx = base_pos + r;
                        if p_idx <= pos_q && cnt < ms {
                            sel_pos[out_off + cnt] = p_idx as u32;
                            cnt += 1usize;
                        }
                    }
                    sh_cnt[0usize] = cnt as u32;
                }
            }
            sync_cube();
        }
    }

    if tid == 0usize {
        let mut cnt = sh_cnt[0usize] as usize;
        let mut p_idx = tail_start;
        while p_idx <= pos_q && cnt < ms {
            sel_pos[out_off + cnt] = p_idx as u32;
            cnt += 1usize;
            p_idx += 1usize;
        }
        sel_cnt[t] = cnt as u32;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn qsa_select_topk_blocks(
    dev: &UmaDevice,
    scores_scratch: &GpuBuffer,
    sel_pos_out: &GpuBuffer,
    sel_cnt_out: &GpuBuffer,
    batch: usize,
    start_pos: usize,
    n_pools: usize,
    n_top_pools: usize,
    ratio: usize,
    max_sel: usize,
) {
    if batch == 0 || max_sel == 0 {
        return;
    }
    unsafe {
        qsa_select_topk_blocks_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(256),
            scores_scratch.as_arg(),
            sel_pos_out.as_arg(),
            sel_cnt_out.as_arg(),
            start_pos as u32,
            n_pools as u32,
            n_top_pools as u32,
            ratio as u32,
            max_sel as u32,
        );
    }
    dev.record_launch();
}

pub fn msa_topk_blocks_gpu(
    dev: &UmaDevice,
    scores_scratch: &GpuBuffer,
    sel_blocks_out: &GpuBuffer,
    batch: usize,
    n_kv_heads: usize,
    n_blocks: usize,
    k_sel: usize,
) {
    msa_topk_blocks_gpu_ex(
        dev,
        scores_scratch,
        sel_blocks_out,
        None,
        batch,
        n_kv_heads,
        n_blocks,
        k_sel,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn msa_topk_blocks_gpu_ex(
    dev: &UmaDevice,
    scores_scratch: &GpuBuffer,
    sel_blocks_out: &GpuBuffer,
    stage_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    batch: usize,
    n_kv_heads: usize,
    n_blocks: usize,
    k_sel: usize,
) {
    if batch == 0 || k_sel == 0 {
        return;
    }
    if n_blocks > 512 {
        let n_chunks = n_blocks.div_ceil(256);
        let n_cand = n_chunks * k_sel;
        let needed = batch * n_kv_heads * n_cand;
        let owned;
        let (stage_vals, stage_idxs) = if let Some((sv, si)) = stage_scratch
            && sv.len >= needed
            && si.len >= needed
        {
            (sv, si)
        } else {
            owned = (dev.empty_f32(needed), dev.empty_u32(needed));
            (&owned.0, &owned.1)
        };
        unsafe {
            msa_topk_stage1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_chunks as u32, n_kv_heads as u32, batch as u32),
                CubeDim::new_1d(256),
                scores_scratch.as_arg(),
                stage_vals.as_arg(),
                stage_idxs.as_arg(),
                n_kv_heads as u32,
                n_blocks as u32,
                k_sel as u32,
            );
            msa_topk_stage2_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, n_kv_heads as u32, 1),
                CubeDim::new_1d(256),
                stage_vals.as_arg(),
                stage_idxs.as_arg(),
                sel_blocks_out.as_arg(),
                n_kv_heads as u32,
                n_cand as u32,
                k_sel as u32,
            );
        }
        dev.record_launch();
        dev.record_launch();
        return;
    }
    unsafe {
        msa_topk_blocks_gpu_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_kv_heads as u32, 1),
            CubeDim::new_1d(256),
            scores_scratch.as_arg(),
            sel_blocks_out.as_arg(),
            n_kv_heads as u32,
            n_blocks as u32,
            k_sel as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn msa_expand_topk_blocks_to_pos(
    dev: &UmaDevice,
    sel_blocks: &GpuBuffer,
    sel_pos: &GpuBuffer,
    sel_cnt: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_kv_heads: usize,
    msa_block_size: usize,
    k_sel: usize,
    max_sel: usize,
) {
    if batch == 0 || k_sel == 0 || max_sel == 0 {
        return;
    }
    unsafe {
        msa_expand_topk_blocks_to_pos_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_kv_heads as u32, 1),
            CubeDim::new_1d(1),
            sel_blocks.as_arg(),
            sel_pos.as_arg(),
            sel_cnt.as_arg(),
            pos_start as u32,
            n_kv_heads as u32,
            msa_block_size as u32,
            k_sel as u32,
            max_sel as u32,
        );
    }
    dev.record_launch();
}
