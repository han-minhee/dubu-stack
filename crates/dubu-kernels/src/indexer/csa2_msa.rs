#[allow(unused_imports)]
use super::qsa_hy4_ernie::*;

use crate::backend::{GpuBuffer, UmaDevice};
use crate::uma_quant_kernels::unpack_ue5m3;

#[allow(unused_imports)]
use super::*;

/// DeepSeek V4.1 CSA2 token compression across blocks of `ratio` tokens:
/// `weights = softmax(gate_logits[blk, 0..ratio])`, `comp_out[blk] = sum_r weights[r] * raw[blk*ratio + r]`.
#[cube(launch_unchecked)]
pub(super) fn csa2_compress_block_kernel(
    raw_vecs: &[f32],
    gate_logits: &[f32],
    comp_out: &mut [f32],
    start_block: u32,
    n_new_blocks: u32,
    ratio: u32,
    vec_dim: u32,
    #[comptime] per_dim_gate: bool,
) {
    let b = CUBE_POS_X as usize;
    let d = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let r_u = ratio as usize;
    let vdim = vec_dim as usize;
    if (b as u32) < n_new_blocks {
        let blk = (start_block as usize) + b;
        let g_base = blk * r_u;
        if per_dim_gate {
            let mut i = d;
            while i < vdim {
                let mut mx = f32::new(-1.0e30_f32);
                for r in 0..r_u {
                    mx = f32::max(mx, gate_logits[(g_base + r) * vdim + i]);
                }
                let mut w_sum = 0.0f32;
                for r in 0..r_u {
                    w_sum += f32::exp(gate_logits[(g_base + r) * vdim + i] - mx);
                }
                let mut acc = 0.0f32;
                for r in 0..r_u {
                    let w = f32::exp(gate_logits[(g_base + r) * vdim + i] - mx) / w_sum;
                    acc += w * raw_vecs[(g_base + r) * vdim + i];
                }
                comp_out[blk * vdim + i] = acc;
                i += cdim;
            }
        } else {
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
}

/// Plane-parallel DeepSeek V4.1 CSA2 Lightning Indexer Score over compressed keys:
/// `scores[t, c] = sum_{h=0..n_idx_heads} head_w[t, h] * max(0, dot(iq[t, h], ik_comp[c]))`.
#[cube(launch_unchecked)]
#[allow(clippy::implicit_saturating_sub)]
pub(super) fn csa2_lightning_score_kernel(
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
pub(super) fn msa_score_blocks_kernel(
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
    csa2_compress_block_ex(
        dev,
        raw_vecs,
        gate_logits,
        comp_out,
        start_block,
        n_new_blocks,
        ratio,
        vec_dim,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn csa2_compress_block_perdim(
    dev: &UmaDevice,
    raw_vecs: &GpuBuffer,
    gate_logits: &GpuBuffer,
    comp_out: &GpuBuffer,
    start_block: usize,
    n_new_blocks: usize,
    ratio: usize,
    vec_dim: usize,
) {
    csa2_compress_block_ex(
        dev,
        raw_vecs,
        gate_logits,
        comp_out,
        start_block,
        n_new_blocks,
        ratio,
        vec_dim,
        true,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn csa2_compress_block_ex(
    dev: &UmaDevice,
    raw_vecs: &GpuBuffer,
    gate_logits: &GpuBuffer,
    comp_out: &GpuBuffer,
    start_block: usize,
    n_new_blocks: usize,
    ratio: usize,
    vec_dim: usize,
    per_dim_gate: bool,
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
            per_dim_gate,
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

/// Score MSA blocks directly against paged `IK_Q4_H` cache (`iq_rot` has already been FWHT-32 rotated).
/// Supports TP head slicing (`iq_head_offset` selects rank-local indexer Q heads).
/// Grid `(n_msa_blocks, n_local_kv_heads, batch)`, `CubeDim(128)` for 1M-context CU saturation.
#[cube(launch_unchecked)]
pub(super) fn msa_score_blocks_q4h_kernel(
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
pub(super) fn msa_topk_stage1_kernel(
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
pub(super) fn msa_topk_stage2_kernel(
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
pub(super) fn msa_expand_topk_blocks_to_pos_kernel(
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
pub(super) fn msa_topk_blocks_gpu_kernel(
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

/// 100% GPU radix Top-K selector for DeepSeek-V4.1 CSA2 scores (`scores[batch, n_items]`).
/// Ignores masked entries (`<= -1.0e20`), breaks ties by ascending index, and emits ascending indices.
#[cube(launch_unchecked)]
pub(super) fn csa2_radix_topk_kernel(
    scores: &[f32],
    sel_ids: &mut [u32],
    sel_cnt: &mut [u32],
    n_items: u32,
    k_sel: u32,
) {
    let t = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let lane = UNIT_POS_PLANE as usize;
    let p_pos = PLANE_POS as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let np = n_items as usize;
    let ks = k_sel as usize;
    let row_off = t * np;
    let out_off = t * ks;

    let mut sh_hist = Shared::<[u32]>::new_slice(16usize * 256usize);
    let mut sh_warp = Shared::<[u32]>::new_slice(MAX_PLANES * 16usize);
    // [0]=cutoff, [1]=rem_eq (0xFFFF_FFFFu32 => take all >= cutoff), [2]=stop, [3]=out_cnt, [4]=eq_before
    let mut sh_ctrl = Shared::<[u32]>::new_slice(8usize);
    let mut sh_gt = Shared::<[u32]>::new_slice(256usize);
    let mut sh_eq = Shared::<[u32]>::new_slice(256usize);

    if tid == 0usize {
        sh_ctrl[0usize] = 0u32;
        sh_ctrl[1usize] = k_sel;
        sh_ctrl[2usize] = select(np == 0usize || k_sel == 0u32, 1u32, 0u32);
        sh_ctrl[3usize] = 0u32;
        sh_ctrl[4usize] = 0u32;
    }
    sync_cube();

    if np > 0usize && k_sel > 0u32 {
        for pass in 0..8usize {
            if sh_ctrl[2usize] != 0u32 {
                break;
            }
            let prefix = sh_ctrl[0usize];
            let rem = sh_ctrl[1usize];
            let shift = (28usize - pass * 4usize) as u32;
            let hi_shift = shift + 4u32;

            for b in 0..16usize {
                sh_hist[b * 256usize + tid] = 0u32;
            }
            let mut p = tid;
            while p < np {
                let v = scores[row_off + p];
                if v > f32::new(-1.0e20_f32) {
                    let key = f32_to_ordered_u32(v);
                    let in_prefix = if pass == 0usize {
                        true
                    } else {
                        (key >> hi_shift) == (prefix >> hi_shift)
                    };
                    if in_prefix {
                        let nib = ((key >> shift) & 0xFu32) as usize;
                        sh_hist[nib * 256usize + tid] += 1u32;
                    }
                }
                p += 256usize;
            }
            sync_cube();

            for b in 0..16usize {
                let s = plane_sum(sh_hist[b * 256usize + tid]);
                if lane == 0usize {
                    sh_warp[p_pos * 16usize + b] = s;
                }
            }
            sync_cube();

            if tid == 0usize {
                let mut total_cnt = 0u32;
                for b in 0..16usize {
                    let mut bc = 0u32;
                    for pl in 0..n_planes {
                        bc += sh_warp[pl * 16usize + b];
                    }
                    sh_warp[b] = bc;
                    total_cnt += bc;
                }
                if pass == 0usize && total_cnt <= rem {
                    sh_ctrl[0usize] = 0u32;
                    sh_ctrl[1usize] = 0xFFFF_FFFFu32;
                    sh_ctrl[2usize] = 1u32;
                } else {
                    let mut r = rem;
                    let mut rev_b = 15usize;
                    loop {
                        let bc = sh_warp[rev_b];
                        if bc > r {
                            let new_pfx = prefix | ((rev_b as u32) << shift);
                            sh_ctrl[0usize] = new_pfx;
                            sh_ctrl[1usize] = r;
                            if pass == 7usize {
                                sh_ctrl[2usize] = 1u32;
                            }
                            break;
                        } else if bc == r {
                            sh_ctrl[0usize] = prefix | ((rev_b as u32) << shift);
                            sh_ctrl[1usize] = 0xFFFF_FFFFu32;
                            sh_ctrl[2usize] = 1u32;
                            break;
                        }
                        r -= bc;
                        if rev_b == 0usize {
                            sh_ctrl[0usize] = prefix;
                            sh_ctrl[1usize] = 0xFFFF_FFFFu32;
                            sh_ctrl[2usize] = 1u32;
                            break;
                        }
                        rev_b -= 1usize;
                    }
                }
            }
            sync_cube();
        }

        let cutoff = sh_ctrl[0usize];
        let rem_eq = sh_ctrl[1usize];
        let take_all = sh_ctrl[1usize] == 0xFFFF_FFFFu32;

        let mut tile = 0usize;
        while tile < np {
            let p = tile + tid;
            let mut is_gt = 0u32;
            let mut is_eq = 0u32;
            if p < np {
                let v = scores[row_off + p];
                if v > f32::new(-1.0e20_f32) {
                    let key = f32_to_ordered_u32(v);
                    if key > cutoff || (take_all && key == cutoff) {
                        is_gt = 1u32;
                    } else if !take_all && key == cutoff {
                        is_eq = 1u32;
                    }
                }
            }
            sh_eq[tid] = is_eq;
            sync_cube();

            let mut off = 1usize;
            while off < 256usize {
                let add = if tid >= off { sh_eq[tid - off] } else { 0u32 };
                sync_cube();
                if tid >= off {
                    sh_eq[tid] += add;
                }
                sync_cube();
                off *= 2usize;
            }

            let eq_before = sh_ctrl[4usize];
            let eq_incl = sh_eq[tid];
            let eq_rank = eq_before + eq_incl - is_eq;
            let tile_eq_total = sh_eq[255usize];
            let take = select(
                (is_gt == 1u32) || (is_eq == 1u32 && eq_rank < rem_eq),
                1u32,
                0u32,
            );

            sh_gt[tid] = take;
            sync_cube();

            let mut off2 = 1usize;
            while off2 < 256usize {
                let add = if tid >= off2 { sh_gt[tid - off2] } else { 0u32 };
                sync_cube();
                if tid >= off2 {
                    sh_gt[tid] += add;
                }
                sync_cube();
                off2 *= 2usize;
            }

            let out_cnt = sh_ctrl[3usize] as usize;
            let emit_incl = sh_gt[tid] as usize;
            let emit_excl = emit_incl - (take as usize);
            if take == 1u32 {
                let dst_idx = out_cnt + emit_excl;
                if dst_idx < ks {
                    sel_ids[out_off + dst_idx] = p as u32;
                }
            }
            let tile_emit_total = sh_gt[255usize] as usize;
            sync_cube();
            if tid == 0usize {
                let next_cnt = out_cnt + tile_emit_total;
                sh_ctrl[3usize] = if next_cnt < ks {
                    next_cnt as u32
                } else {
                    k_sel
                };
                sh_ctrl[4usize] = eq_before + tile_eq_total;
            }
            sync_cube();
            tile += 256usize;
        }
    }

    if tid == 0usize {
        sel_cnt[t] = sh_ctrl[3usize];
    }
}

#[cube(launch_unchecked)]
pub(super) fn csa2_macro_pool_kernel(
    scores: &[f32],
    macro_scores: &mut [f32],
    n_comp: u32,
    cand_bs: u32,
    n_macro: u32,
) {
    let t = CUBE_POS_X as usize;
    let b = (CUBE_POS_Y as usize) * (CUBE_DIM_X as usize) + (UNIT_POS_X as usize);
    let nm = n_macro as usize;
    if b < nm {
        let nc = n_comp as usize;
        let bs = cand_bs as usize;
        let lo = b * bs;
        let hi_raw = lo + bs;
        let hi = select(hi_raw < nc, hi_raw, nc);
        let row_off = t * nc;
        let mut mx = f32::new(-1.0e30_f32);
        for p in lo..hi {
            mx = f32::max(mx, scores[row_off + p]);
        }
        macro_scores[t * nm + b] = mx;
    }
}

#[cube(launch_unchecked)]
pub(super) fn csa2_filter_by_macro_kernel(
    scores: &[f32],
    top_macro_ids: &[u32],
    top_macro_cnt: &[u32],
    filtered: &mut [f32],
    n_comp: u32,
    cand_bs: u32,
    k_macro: u32,
) {
    let t = CUBE_POS_X as usize;
    let p = (CUBE_POS_Y as usize) * (CUBE_DIM_X as usize) + (UNIT_POS_X as usize);
    let nc = n_comp as usize;
    if p < nc {
        let bs = cand_bs as usize;
        let macro_b = (p / bs) as u32;
        let cnt = top_macro_cnt[t] as usize;
        let id_base = t * (k_macro as usize);
        let mut keep = false;
        for j in 0..cnt {
            if top_macro_ids[id_base + j] == macro_b {
                keep = true;
            }
        }
        let idx = t * nc + p;
        filtered[idx] = select(keep, scores[idx], f32::new(-1.0e30_f32));
    }
}

/// 100% GPU Top-K selection for DeepSeek-V4.1 CSA2 compressed KV entries (supports optional
/// two-stage candidate-block filtering matching `cand_bs` / `cand_topk`).
#[allow(clippy::too_many_arguments)]
pub fn csa2_select_topk(
    dev: &UmaDevice,
    scores: &GpuBuffer,
    sel_ids: &GpuBuffer,
    sel_cnts: &GpuBuffer,
    batch: usize,
    n_comp_avail: usize,
    k_sel: usize,
    cand_bs: usize,
    cand_topk: usize,
) {
    if batch == 0 || n_comp_avail == 0 || k_sel == 0 {
        return;
    }
    let use_cand = cand_bs > 0 && cand_topk > 0 && n_comp_avail > cand_bs * cand_topk;
    if use_cand {
        let n_macro = n_comp_avail.div_ceil(cand_bs);
        let k_macro = cand_topk.min(n_macro);
        let macro_scores = dev.empty_f32(batch * n_macro);
        let top_macro_ids = dev.empty_u32(batch * k_macro);
        let top_macro_cnt = dev.empty_u32(batch);
        let filtered = dev.empty_f32(batch * n_comp_avail);

        let y_macro = n_macro.div_ceil(256).max(1) as u32;
        let y_comp = n_comp_avail.div_ceil(256).max(1) as u32;
        unsafe {
            csa2_macro_pool_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, y_macro, 1),
                CubeDim::new_1d(256),
                scores.as_arg(),
                macro_scores.as_arg(),
                n_comp_avail as u32,
                cand_bs as u32,
                n_macro as u32,
            );
            csa2_radix_topk_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, 1, 1),
                CubeDim::new_1d(256),
                macro_scores.as_arg(),
                top_macro_ids.as_arg(),
                top_macro_cnt.as_arg(),
                n_macro as u32,
                k_macro as u32,
            );
            csa2_filter_by_macro_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, y_comp, 1),
                CubeDim::new_1d(256),
                scores.as_arg(),
                top_macro_ids.as_arg(),
                top_macro_cnt.as_arg(),
                filtered.as_arg(),
                n_comp_avail as u32,
                cand_bs as u32,
                k_macro as u32,
            );
            csa2_radix_topk_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, 1, 1),
                CubeDim::new_1d(256),
                filtered.as_arg(),
                sel_ids.as_arg(),
                sel_cnts.as_arg(),
                n_comp_avail as u32,
                k_sel as u32,
            );
        }
        dev.record_launch();
        dev.record_launch();
        dev.record_launch();
        dev.record_launch();
    } else {
        unsafe {
            csa2_radix_topk_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, 1, 1),
                CubeDim::new_1d(256),
                scores.as_arg(),
                sel_ids.as_arg(),
                sel_cnts.as_arg(),
                n_comp_avail as u32,
                k_sel as u32,
            );
        }
        dev.record_launch();
    }
}
