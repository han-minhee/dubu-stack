use crate::kernels::backend::{Device, GpuBuffer};

use super::*;

/// Mean-pool completed blocks of raw indexer keys `[compress_ratio, idx_dim]` into
/// pooled indexer blocks `ik_pool [block_idx, idx_dim]`.
#[cube(launch_unchecked)]
pub(super) fn qsa_pool_keys_kernel(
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
pub(super) fn qsa_pool_norm_rope_keys_kernel(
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
pub(super) fn qsa_score_blocks_kernel(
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
            scores_out[t * np + p] = f32::new(-1.0e30);
        }
    }
}

pub fn qsa_pool_keys(
    dev: &Device,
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
    dev: &Device,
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
    dev: &Device,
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

/// 100% GPU Qwen4 QSA top-K block selector + causal tail expansion using an atomic-free
/// 4-bit-per-pass MSB radix Top-K + parallel prefix emit (eliminating O(K*N) passes).
#[cube(launch_unchecked)]
#[allow(clippy::implicit_saturating_sub)]
pub(super) fn qsa_select_topk_blocks_kernel(
    scores: &mut [f32],
    sel_pos: &mut [u32],
    sel_cnt: &mut [u32],
    start_pos: u32,
    n_pools: u32,
    n_top_pools: u32,
    ratio: u32,
    max_sel: u32,
    #[comptime] tail_at_my_pool: bool,
) {
    let t = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let lane = UNIT_POS_PLANE as usize;
    let p_pos = PLANE_POS as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let np_in = n_pools as usize;
    let n_top = n_top_pools;
    let rat = ratio as usize;
    let ms = max_sel as usize;
    let pos_q = (start_pos as usize) + t;
    let np = if tail_at_my_pool {
        let my_pool = pos_q / rat;
        if my_pool < np_in { my_pool } else { np_in }
    } else {
        np_in
    };
    let tail_start = np * rat;
    let row_off = t * np_in;
    let out_off = t * ms;

    let mut sh_hist = Shared::<[u32]>::new_slice(16usize * 256usize);
    let mut sh_warp = Shared::<[u32]>::new_slice(MAX_PLANES * 16usize);
    // [0]=cutoff, [1]=rem_eq (0xFFFF_FFFFu32 => take all >= cutoff), [2]=stop, [3]=out_cnt, [4]=eq_before
    let mut sh_ctrl = Shared::<[u32]>::new_slice(8usize);
    let mut sh_gt = Shared::<[u32]>::new_slice(256usize);
    let mut sh_eq = Shared::<[u32]>::new_slice(256usize);

    if tid == 0usize {
        sh_ctrl[0usize] = 0u32;
        sh_ctrl[1usize] = n_top;
        sh_ctrl[2usize] = select(np == 0usize || n_top == 0u32, 1u32, 0u32);
        sh_ctrl[3usize] = 0u32;
        sh_ctrl[4usize] = 0u32;
    }
    sync_cube();

    if np > 0usize && n_top > 0u32 {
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
                if v > f32::new(-1.0e20) {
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
                if v > f32::new(-1.0e20) {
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
            let take = (is_gt == 1u32) || (is_eq == 1u32 && eq_rank < rem_eq);

            let mut emit_n = 0u32;
            if take {
                let p_base = p * rat;
                if p_base <= pos_q {
                    let avail = pos_q + 1usize - p_base;
                    emit_n = if avail < rat { avail as u32 } else { ratio };
                }
            }
            sh_gt[tid] = emit_n;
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
            let emit_excl = emit_incl - (emit_n as usize);
            let p_base = p * rat;
            if emit_n > 0u32 {
                for r in 0..(emit_n as usize) {
                    let dst_idx = out_cnt + emit_excl + r;
                    if dst_idx < ms {
                        sel_pos[out_off + dst_idx] = (p_base + r) as u32;
                    }
                }
            }
            let tile_emit_total = sh_gt[255usize] as usize;
            sync_cube();
            if tid == 0usize {
                let next_cnt = out_cnt + tile_emit_total;
                sh_ctrl[3usize] = if next_cnt < ms {
                    next_cnt as u32
                } else {
                    max_sel
                };
                sh_ctrl[4usize] = eq_before + tile_eq_total;
            }
            sync_cube();
            tile += 256usize;
        }
    }

    let out_cnt = sh_ctrl[3usize] as usize;
    let tail_avail = if tail_start <= pos_q {
        pos_q + 1usize - tail_start
    } else {
        0usize
    };
    let tail_room = if out_cnt < ms { ms - out_cnt } else { 0usize };
    let tail_cnt = if tail_avail < tail_room {
        tail_avail
    } else {
        tail_room
    };
    let mut k = tid;
    while k < tail_cnt {
        sel_pos[out_off + out_cnt + k] = (tail_start + k) as u32;
        k += 256usize;
    }
    if tid == 0usize {
        sel_cnt[t] = (out_cnt + tail_cnt) as u32;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn hy4_kpool_finalize_kernel(
    ik_raw: &[f32],
    ape: &[f32],
    norm_w: &[f32],
    ik_pool: &mut [f32],
    start_block: u32,
    kpool: u32,
    idx_dim: u32,
    rot_dim: u32,
    rope_offset: u32,
    theta: f32,
    eps: f32,
    #[comptime] neox: bool,
) {
    let blk = (start_block as usize) + (CUBE_POS_X as usize);
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let dim = idx_dim as usize;
    let kp = kpool as usize;
    let raw_stride = 2usize * dim;

    let mut sh = Shared::<[f32]>::new_slice(MAX_QSA_IDX_DIM);
    let mut sh_ss = Shared::<[f32]>::new_slice(MAX_PLANES);

    let mut local_ss = 0.0f32;
    let mut d = tid;
    while d < dim {
        let mut mx = f32::new(-1.0e30);
        for m in 0..kp {
            let pos = blk * kp + m;
            let lg = ik_raw[pos * raw_stride + dim + d] + ape[m * dim + d];
            mx = f32::max(mx, lg);
        }
        let mut ex_sum = 0.0f32;
        let mut w_sum = 0.0f32;
        for m in 0..kp {
            let pos = blk * kp + m;
            let lg = ik_raw[pos * raw_stride + dim + d] + ape[m * dim + d];
            let ex = f32::exp(lg - mx);
            ex_sum += ex;
            w_sum += ex * ik_raw[pos * raw_stride + d];
        }
        let val = w_sum / f32::max(ex_sum, 1.0e-30_f32);
        sh[d] = val;
        local_ss += val * val;
        d += cdim;
    }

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
    let mut d2 = tid;
    while d2 < dim {
        sh[d2] = sh[d2] * inv_rms * norm_w[d2];
        d2 += cdim;
    }
    sync_cube();

    let pos = (blk * kp) as u32;
    let ro = rope_offset as usize;
    let rdim = rot_dim as usize;
    let half_r = rdim / 2usize;
    let mut d3 = tid;
    while d3 < dim {
        let val = sh[d3];
        let out = if d3 >= ro && d3 < ro + rdim {
            let rd = d3 - ro;
            let pair_idx = if neox {
                select(rd < half_r, rd, rd - half_r)
            } else {
                rd / 2usize
            };
            let inv_freq = f32::powf(
                theta,
                -2.0f32 * f32::cast_from(pair_idx as u32) / f32::cast_from(rot_dim),
            );
            let angle = f32::cast_from(pos) * inv_freq;
            let cos_a = f32::cos(angle);
            let sin_a = f32::sin(angle);
            let partner_rd = if neox {
                select(rd < half_r, rd + half_r, rd - half_r)
            } else {
                select((rd % 2usize) == 0usize, rd + 1usize, rd - 1usize)
            };
            let is_first = if neox {
                rd < half_r
            } else {
                (rd % 2usize) == 0usize
            };
            let vp = sh[ro + partner_rd];
            select(is_first, val * cos_a - vp * sin_a, vp * sin_a + val * cos_a)
        } else {
            val
        };
        ik_pool[blk * dim + d3] = out;
        d3 += cdim;
    }
}

#[cube(launch_unchecked)]
pub(super) fn hca_add_ape_rows_kernel(
    gate_logits: &mut [f32],
    ape: &[f32],
    pos_start: u32,
    total_elems: u32,
    ratio: u32,
    head_dim: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (total_elems as usize) {
        let hd = head_dim as usize;
        let t = idx / hd;
        let d = idx % hd;
        let pos_in_block = ((pos_start as usize) + t) % (ratio as usize);
        gate_logits[idx] += ape[pos_in_block * hd + d];
    }
}

#[cube(launch_unchecked)]
pub(super) fn hca_compress_blocks_elemwise_kernel(
    raw_vecs: &[f32],
    gate_logits: &[f32],
    comp_out: &mut [f32],
    start_block: u32,
    n_new_blocks: u32,
    ratio: u32,
    head_dim: u32,
) {
    let b = CUBE_POS_X as usize;
    let d = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let r_u = ratio as usize;
    let hd = head_dim as usize;

    if (b as u32) < n_new_blocks {
        let blk = (start_block as usize) + b;
        let row_base = blk * r_u;
        let mut i = d;
        while i < hd {
            let mut mx = f32::new(-1.0e30);
            for r in 0..r_u {
                mx = f32::max(mx, gate_logits[(row_base + r) * hd + i]);
            }
            let mut w_sum = 0.0f32;
            let mut acc = 0.0f32;
            for r in 0..r_u {
                let w = f32::exp(gate_logits[(row_base + r) * hd + i] - mx);
                w_sum += w;
                acc += w * raw_vecs[(row_base + r) * hd + i];
            }
            comp_out[blk * hd + i] = select(w_sum > 0.0f32, acc / w_sum, 0.0f32);
            i += cdim;
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
pub(super) fn ernie_dsa_lightning_score_kernel(
    iq: &[f32],
    ik: &[f32],
    head_weights: &[f32],
    scores_out: &mut [f32],
    pos_start: u32,
    n_idx_heads: u32,
    idx_dim: u32,
    n_kv: u32,
    local_window: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let t = CUBE_POS_X as usize;
    let k_pos = (CUBE_POS_Y * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let pdim = PLANE_DIM as usize;
    let nk = n_kv as usize;
    let nh = n_idx_heads as usize;
    let dim = idx_dim as usize;
    let lw = local_window as usize;
    let pos_q = (pos_start as usize) + t;

    if k_pos < nk {
        if k_pos <= pos_q {
            if lw > 0usize && k_pos + lw > pos_q {
                if UNIT_POS_PLANE == 0u32 {
                    scores_out[t * nk + k_pos] = f32::new(1.0e30);
                }
            } else {
                let k_off = k_pos * dim;
                let mut sum_h = 0.0f32;
                for h in 0..nh {
                    let q_off = (t * nh + h) * dim;
                    let mut local_dot = 0.0f32;
                    let mut d = lane;
                    while d < dim {
                        local_dot += iq[q_off + d] * ik[k_off + d];
                        d += pdim;
                    }
                    let dot = plane_sum(local_dot);
                    sum_h += head_weights[t * nh + h] * f32::max(dot, 0.0f32);
                }
                if UNIT_POS_PLANE == 0u32 {
                    scores_out[t * nk + k_pos] = sum_h;
                }
            }
        } else if UNIT_POS_PLANE == 0u32 {
            scores_out[t * nk + k_pos] = f32::new(-1.0e30);
        }
    }
}

/// Fused HY4 pooled indexer finalizer across `n_new_blocks`:
/// per-channel softmax(ig + ape) weighted sum of iv + RMSNorm + trailing RoPE at `blk * kpool`.
#[allow(clippy::too_many_arguments)]
pub fn hy4_kpool_finalize(
    dev: &Device,
    ik_raw: &GpuBuffer,
    ape: &GpuBuffer,
    norm_w: &GpuBuffer,
    ik_pool: &GpuBuffer,
    start_block: usize,
    n_new_blocks: usize,
    kpool: usize,
    idx_dim: usize,
    rot_dim: usize,
    rope_offset: usize,
    theta: f32,
    eps: f32,
    neox: bool,
) {
    if n_new_blocks == 0 {
        return;
    }
    assert!(idx_dim <= MAX_QSA_IDX_DIM);
    let p = dev.profile.plane_dim.max(1);
    let desired = (idx_dim as u32).clamp(p, 256);
    let cube_dim = desired.div_ceil(p).saturating_mul(p).clamp(p, 256);
    unsafe {
        hy4_kpool_finalize_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_new_blocks as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            ik_raw.as_arg(),
            ape.as_arg(),
            norm_w.as_arg(),
            ik_pool.as_arg(),
            start_block as u32,
            kpool as u32,
            idx_dim as u32,
            rot_dim as u32,
            rope_offset as u32,
            theta,
            eps,
            neox,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
pub(super) fn hy4_lightning_score_pools_kernel(
    iq: &[f32],
    ik_pool: &[f32],
    head_weights: &[f32],
    scores_out: &mut [f32],
    pos_start: u32,
    n_idx_heads: u32,
    idx_dim: u32,
    n_pools: u32,
    kpool: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let t = CUBE_POS_X as usize;
    let p = (CUBE_POS_Y * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let pdim = PLANE_DIM as usize;
    let np = n_pools as usize;
    let nh = n_idx_heads as usize;
    let dim = idx_dim as usize;
    let kp = kpool as usize;
    let pos_q = (pos_start as usize) + t;
    let my_pool = pos_q / kp;

    if p < np {
        if p < my_pool {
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
                sum_h += head_weights[t * nh + h] * f32::max(dot, 0.0f32);
            }
            if UNIT_POS_PLANE == 0u32 {
                scores_out[t * np + p] = sum_h;
            }
        } else if UNIT_POS_PLANE == 0u32 {
            scores_out[t * np + p] = f32::new(-1.0e30);
        }
    }
}

/// Score pooled HY4 indexer keys `p < pos_q / kpool` with `sum_h w[t,h] * max(0, dot(iq[t,h], ik_pool[p]))`.
#[allow(clippy::too_many_arguments)]
pub fn hy4_lightning_score_pools(
    dev: &Device,
    iq: &GpuBuffer,
    ik_pool: &GpuBuffer,
    head_weights: &GpuBuffer,
    scores_out: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_idx_heads: usize,
    idx_dim: usize,
    n_pools: usize,
    kpool: usize,
) {
    if batch == 0 || n_pools == 0 {
        return;
    }
    let pdim = dev.profile.plane_dim.max(32);
    let cube_dim = (pdim * 4).clamp(128, 256);
    let n_planes = (cube_dim / pdim) as usize;
    let cubes_y = n_pools.div_ceil(n_planes).max(1) as u32;
    unsafe {
        hy4_lightning_score_pools_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            iq.as_arg(),
            ik_pool.as_arg(),
            head_weights.as_arg(),
            scores_out.as_arg(),
            pos_start as u32,
            n_idx_heads as u32,
            idx_dim as u32,
            n_pools as u32,
            kpool as u32,
        );
    }
    dev.record_launch();
}

/// Select top-K history pools (`0..pos_q/kpool`) and append the query token's own tail pool `(pos_q/kpool)*kpool..=pos_q`.
#[allow(clippy::too_many_arguments)]
pub fn hy4_select_topk_blocks(
    dev: &Device,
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
            true,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn qsa_select_topk_blocks(
    dev: &Device,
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
            false,
        );
    }
    dev.record_launch();
}

/// Add periodic intra-block APE (`[ratio, head_dim]`) in-place onto HCA gate logits `[batch, head_dim]`.
pub fn hca_add_ape_rows(
    dev: &Device,
    gate_logits: &GpuBuffer,
    ape: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    ratio: usize,
    head_dim: usize,
) {
    let total = batch * head_dim;
    if total == 0 || ratio == 0 {
        return;
    }
    let cube_dim = 256u32;
    let cubes = (total as u32).div_ceil(cube_dim);
    unsafe {
        hca_add_ape_rows_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            gate_logits.as_arg(),
            ape.as_arg(),
            pos_start as u32,
            total as u32,
            ratio as u32,
            head_dim as u32,
        );
    }
    dev.record_launch();
}

/// Elementwise HCA block compressor: softmax over `ratio` per channel `d`, weighted sum of `raw_vecs`.
#[allow(clippy::too_many_arguments)]
pub fn hca_compress_blocks_elemwise(
    dev: &Device,
    raw_vecs: &GpuBuffer,
    gate_logits: &GpuBuffer,
    comp_out: &GpuBuffer,
    start_block: usize,
    n_new_blocks: usize,
    ratio: usize,
    head_dim: usize,
) {
    if n_new_blocks == 0 || ratio == 0 || head_dim == 0 {
        return;
    }
    let cube_dim = (head_dim as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        hca_compress_blocks_elemwise_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_new_blocks as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            raw_vecs.as_arg(),
            gate_logits.as_arg(),
            comp_out.as_arg(),
            start_block as u32,
            n_new_blocks as u32,
            ratio as u32,
            head_dim as u32,
        );
    }
    dev.record_launch();
}

/// Ling-3.3 CSA indexer pool finalize: APE weighted softmax pooling over `kpool` raw tokens,
/// LayerNorm (`norm_w`, `norm_b`), and leading/offset interleaved or NeoX RoPE at `pos = blk * kpool`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn csa_kpool_finalize_kernel(
    ik_raw: &[f32],
    ape: &[f32],
    norm_w: &[f32],
    norm_b: &[f32],
    ik_pool: &mut [f32],
    start_block: u32,
    kpool: u32,
    idx_dim: u32,
    rot_dim: u32,
    rope_offset: u32,
    theta: f32,
    eps: f32,
    #[comptime] neox: bool,
) {
    let blk = (start_block as usize) + (CUBE_POS_X as usize);
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let dim = idx_dim as usize;
    let kp = kpool as usize;
    let raw_stride = 2usize * dim;

    let mut sh = Shared::<[f32]>::new_slice(MAX_QSA_IDX_DIM);
    let mut sh_red = Shared::<[f32]>::new_slice(MAX_PLANES);

    let mut local_sum = 0.0f32;
    let mut d = tid;
    while d < dim {
        let mut mx = f32::new(-1.0e30);
        for m in 0..kp {
            let pos = blk * kp + m;
            let lg = ik_raw[pos * raw_stride + dim + d] + ape[m * dim + d];
            mx = f32::max(mx, lg);
        }
        let mut ex_sum = 0.0f32;
        let mut w_sum = 0.0f32;
        for m in 0..kp {
            let pos = blk * kp + m;
            let lg = ik_raw[pos * raw_stride + dim + d] + ape[m * dim + d];
            let ex = f32::exp(lg - mx);
            ex_sum += ex;
            w_sum += ex * ik_raw[pos * raw_stride + d];
        }
        let val = w_sum / f32::max(ex_sum, 1.0e-30_f32);
        sh[d] = val;
        local_sum += val;
        d += cdim;
    }

    let plane_s = plane_sum(local_sum);
    if UNIT_POS_PLANE == 0u32 {
        sh_red[PLANE_POS as usize] = plane_s;
    }
    sync_cube();
    let n_planes = cdim / (PLANE_DIM as usize);
    let mut total_s = 0.0f32;
    for p in 0..n_planes {
        total_s += sh_red[p];
    }
    let mean = total_s / f32::cast_from(idx_dim);

    let mut local_var = 0.0f32;
    let mut d_v = tid;
    while d_v < dim {
        let diff = sh[d_v] - mean;
        local_var += diff * diff;
        d_v += cdim;
    }
    let plane_v = plane_sum(local_var);
    if UNIT_POS_PLANE == 0u32 {
        sh_red[PLANE_POS as usize] = plane_v;
    }
    sync_cube();
    let mut total_v = 0.0f32;
    for p in 0..n_planes {
        total_v += sh_red[p];
    }
    let inv_std = 1.0f32 / f32::sqrt(total_v / f32::cast_from(idx_dim) + eps);
    let mut d2 = tid;
    while d2 < dim {
        sh[d2] = (sh[d2] - mean) * inv_std * norm_w[d2] + norm_b[d2];
        d2 += cdim;
    }
    sync_cube();

    let pos = (blk * kp) as u32;
    let ro = rope_offset as usize;
    let rdim = rot_dim as usize;
    let half_r = rdim / 2usize;
    let mut d3 = tid;
    while d3 < dim {
        let val = sh[d3];
        let out = if d3 >= ro && d3 < ro + rdim {
            let rd = d3 - ro;
            let pair_idx = if neox {
                select(rd < half_r, rd, rd - half_r)
            } else {
                rd / 2usize
            };
            let inv_freq = f32::powf(
                theta,
                -2.0f32 * f32::cast_from(pair_idx as u32) / f32::cast_from(rot_dim),
            );
            let angle = f32::cast_from(pos) * inv_freq;
            let cos_a = f32::cos(angle);
            let sin_a = f32::sin(angle);
            let partner_rd = if neox {
                select(rd < half_r, rd + half_r, rd - half_r)
            } else {
                select((rd % 2usize) == 0usize, rd + 1usize, rd - 1usize)
            };
            let is_first = if neox {
                rd < half_r
            } else {
                (rd % 2usize) == 0usize
            };
            let vp = sh[ro + partner_rd];
            select(is_first, val * cos_a - vp * sin_a, vp * sin_a + val * cos_a)
        } else {
            val
        };
        ik_pool[blk * dim + d3] = out;
        d3 += cdim;
    }
}

/// Finalize `n_new_blocks` CSA indexer pools with weighted APE pooling, LayerNorm, and RoPE.
#[allow(clippy::too_many_arguments)]
pub fn csa_kpool_finalize(
    dev: &Device,
    ik_raw: &GpuBuffer,
    ape: &GpuBuffer,
    norm_w: &GpuBuffer,
    norm_b: &GpuBuffer,
    ik_pool: &GpuBuffer,
    start_block: usize,
    n_new_blocks: usize,
    kpool: usize,
    idx_dim: usize,
    rot_dim: usize,
    rope_offset: usize,
    theta: f32,
    eps: f32,
    neox: bool,
) {
    if n_new_blocks == 0 {
        return;
    }
    assert!(
        idx_dim <= MAX_QSA_IDX_DIM,
        "csa_kpool_finalize idx_dim={idx_dim} exceeds MAX_QSA_IDX_DIM={MAX_QSA_IDX_DIM}"
    );
    let p = dev.profile.plane_dim.max(1);
    let desired = (idx_dim as u32).clamp(p, 256);
    let cube_dim = (desired.div_ceil(p) * p).clamp(p, 256);
    unsafe {
        csa_kpool_finalize_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_new_blocks as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            ik_raw.as_arg(),
            ape.as_arg(),
            norm_w.as_arg(),
            norm_b.as_arg(),
            ik_pool.as_arg(),
            start_block as u32,
            kpool as u32,
            idx_dim as u32,
            rot_dim as u32,
            rope_offset as u32,
            theta,
            eps,
            neox,
        );
    }
    dev.record_launch();
}

/// ERNIE 5.5 MLA-DSA Lightning Indexer over uncompressed token keys `ik [n_kv, idx_dim]`:
/// `scores[t, k] = sum_h head_weights[t, h] * max(0, dot(iq[t, h], ik[k]))`,
/// pinning keys inside `local_window` to `+1e30` and causal future `k > pos_q` to `-1e30`.
#[allow(clippy::too_many_arguments)]
pub fn ernie_dsa_lightning_score(
    dev: &Device,
    iq: &GpuBuffer,
    ik: &GpuBuffer,
    head_weights: &GpuBuffer,
    scores_out: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_idx_heads: usize,
    idx_dim: usize,
    n_kv: usize,
    local_window: usize,
) {
    if batch == 0 || n_kv == 0 {
        return;
    }
    let cube_dim = dev.cube_dim_1d(128);
    let planes_per_cube = (cube_dim / dev.profile.plane_dim).max(1);
    let y_cubes = (n_kv as u32).div_ceil(planes_per_cube);
    unsafe {
        ernie_dsa_lightning_score_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, y_cubes, 1),
            CubeDim::new_1d(cube_dim),
            iq.as_arg(),
            ik.as_arg(),
            head_weights.as_arg(),
            scores_out.as_arg(),
            pos_start as u32,
            n_idx_heads as u32,
            idx_dim as u32,
            n_kv as u32,
            local_window as u32,
        );
    }
    dev.record_launch();
}
