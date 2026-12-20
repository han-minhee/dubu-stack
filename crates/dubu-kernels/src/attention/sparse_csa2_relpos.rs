#[allow(unused_imports)]
use super::decode::*;
#[allow(unused_imports)]
use super::mla::*;
#[allow(unused_imports)]
use super::prefill::*;

use crate::backend::{GpuBuffer, UmaDevice};

#[allow(unused_imports)]
use super::*;

/// DeepSeek V4.1 CSA2 attention combining local sliding-window raw KV cache (paged F16/Q8_0,
/// where `K == V` tied latent) and selected compressed F32 KV latent rows `[n_comp, kv_dim]`.
#[cube(launch_unchecked)]
pub(super) fn csa2_flash_attention_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    comp_kv: &[f32],
    sel_comp_ids: &[u32],
    sel_comp_counts: &[u32],
    sinks: &[f32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    max_sel_comp: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let kv_len = (pos_start as usize) + b + 1usize;
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };
    let n_comp = sel_comp_counts[b] as usize;
    let comp_sel_base = b * (max_sel_comp as usize);

    let q_base = (b * nh + h) * hd;
    let d1 = tid + cdim;
    let q0 = if tid < hd { q[q_base + tid] } else { 0.0f32 };
    let q1 = if d1 < hd { q[q_base + d1] } else { 0.0f32 };

    let mut sh_planes = Shared::<[f32]>::new_slice(MAX_PLANES);
    let n_planes = cdim / (PLANE_DIM as usize);
    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
    }
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    // 1. Local raw sliding window (`K == V` tied)
    for t in t_start..kv_len {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base = (phys_blk * (block_size as usize) + slot) * (row_stride_u32 as usize);

        let k0 = if tid < hd {
            read_kv_elem(k_cache, row_base, tid, kv_q8)
        } else {
            0.0f32
        };
        let k1 = if d1 < hd {
            read_kv_elem(k_cache, row_base, d1, kv_q8)
        } else {
            0.0f32
        };
        let dot = cube_dot_reduce(q0 * k0 + q1 * k1, &mut sh_planes, n_planes);
        let score = dot * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);
        acc0 = acc0 * alpha + p * k0;
        acc1 = acc1 * alpha + p * k1;
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    // 2. Selected compressed KV latent rows (`comp_kv [c, hd]`, `K == V`)
    for s in 0..n_comp {
        let c_idx = sel_comp_ids[comp_sel_base + s] as usize;
        let c_off = c_idx * hd;
        let c0 = if tid < hd {
            comp_kv[c_off + tid]
        } else {
            0.0f32
        };
        let c1 = if d1 < hd { comp_kv[c_off + d1] } else { 0.0f32 };
        let dot = cube_dot_reduce(q0 * c0 + q1 * c1, &mut sh_planes, n_planes);
        let score = dot * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);
        acc0 = acc0 * alpha + p * c0;
        acc1 = acc1 * alpha + p * c1;
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    if tid < hd {
        out[q_base + tid] = select(l_i > 0.0f32, acc0 / l_i, 0.0f32);
    }
    if d1 < hd {
        out[q_base + d1] = select(l_i > 0.0f32, acc1 / l_i, 0.0f32);
    }
}

/// Wave32 single-plane & Split-KV DeepSeek-V4.1 CSA2 FlashAttention (`head_dim in {128, 256, 512}`).
/// Zero `sync_cube()` barriers: each 32-lane plane owns one query head (`d0..d3` vec4 registers),
/// computes both local raw KV (`K == V` tied) and selected compressed KV (`K == V` tied), and either
/// writes directly (`direct_out = true`) or emits partial `(acc, m, l)` to `split_buf`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn csa2_flash_attention_split_kv_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    comp_kv: &[f32],
    sel_comp_ids: &[u32],
    sel_comp_counts: &[u32],
    sinks: &[f32],
    out: &mut [f32],
    split_buf: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    max_sel_comp: u32,
    scale: f32,
    #[comptime] words_per_lane: u32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] split_kv: u32,
    #[comptime] direct_out: bool,
) {
    let n_splits = split_kv as usize;
    let h = CUBE_POS_X as usize;
    let split_id = CUBE_POS_Y as usize;
    let b = CUBE_POS_Z as usize;
    let lane = UNIT_POS_X as usize;
    let nh = n_heads as usize;
    let hd = head_dim as usize;
    let bs = block_size as usize;
    let rstride = row_stride_u32 as usize;

    let d0 = lane * 4usize;
    let d1 = (lane + 32usize) * 4usize;
    let d2 = (lane + 64usize) * 4usize;
    let d3 = (lane + 96usize) * 4usize;

    let q_base = (b * nh + h) * hd;
    let q0 = load_sh_vec4(q, q_base + d0);
    let q1 = if words_per_lane >= 2u32 {
        load_sh_vec4(q, q_base + d1)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };
    let q2 = if words_per_lane == 4u32 {
        load_sh_vec4(q, q_base + d2)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };
    let q3 = if words_per_lane == 4u32 {
        load_sh_vec4(q, q_base + d3)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };

    let kv_len = (pos_start as usize) + b + 1usize;
    let win = window_size as usize;
    let t_start = if win > 0usize && kv_len > win {
        kv_len - win
    } else {
        0usize
    };
    let local_len = kv_len - t_start;
    let n_comp = sel_comp_counts[b] as usize;
    let comp_sel_base = b * (max_sel_comp as usize);
    let total_len = local_len + n_comp;

    let chunk = total_len.div_ceil(n_splits);
    let idx_start = split_id * chunk;
    let idx_end_raw = idx_start + chunk;
    let idx_end = select(idx_end_raw < total_len, idx_end_raw, total_len);

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks && split_id == 0usize {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
    }
    let mut acc0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc3 = Vector::<f32, Const<4>>::new(0.0f32);

    let in_sub = (d0 % 32usize) / 4usize;
    let q8_off0 = (d0 / 32usize) * 9usize;
    let q8_off1 = (d1 / 32usize) * 9usize;
    let q8_off2 = (d2 / 32usize) * 9usize;
    let q8_off3 = (d3 / 32usize) * 9usize;

    // 1. Local sliding window (`K == V` tied)
    let loc_end = select(idx_end < local_len, idx_end, local_len);
    if idx_start < loc_end {
        for idx in idx_start..loc_end {
            let t = t_start + idx;
            let blk_idx = t / bs;
            let slot = t % bs;
            let phys_blk = block_table[blk_idx] as usize;
            let row_base = (phys_blk * bs + slot) * rstride;

            let k0 = read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub, kv_q8);
            let mut local_dot = vec4_dot(q0, k0);
            let k1 = if words_per_lane >= 2u32 {
                let kv = read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub, kv_q8);
                local_dot += vec4_dot(q1, kv);
                kv
            } else {
                Vector::<f32, Const<4>>::new(0.0f32)
            };
            let k2 = if words_per_lane == 4u32 {
                let kv = read_kv_vec4(k_cache, row_base, d2, q8_off2, in_sub, kv_q8);
                local_dot += vec4_dot(q2, kv);
                kv
            } else {
                Vector::<f32, Const<4>>::new(0.0f32)
            };
            let k3 = if words_per_lane == 4u32 {
                let kv = read_kv_vec4(k_cache, row_base, d3, q8_off3, in_sub, kv_q8);
                local_dot += vec4_dot(q3, kv);
                kv
            } else {
                Vector::<f32, Const<4>>::new(0.0f32)
            };

            let score = plane_sum(local_dot) * scale;
            let m_new = f32::max(m_i, score);
            let alpha = f32::exp(m_i - m_new);
            let p = f32::exp(score - m_new);
            let va = Vector::new(alpha);
            let vp = Vector::new(p);
            acc0 = fma(vp, k0, acc0 * va);
            if words_per_lane >= 2u32 {
                acc1 = fma(vp, k1, acc1 * va);
            }
            if words_per_lane == 4u32 {
                acc2 = fma(vp, k2, acc2 * va);
                acc3 = fma(vp, k3, acc3 * va);
            }
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
    }

    // 2. Selected compressed KV latent rows (`comp_kv [c, hd]`, `K == V`)
    let comp_start = select(idx_start > local_len, idx_start, local_len);
    if comp_start < idx_end {
        for idx in comp_start..idx_end {
            let s = idx - local_len;
            let c_idx = sel_comp_ids[comp_sel_base + s] as usize;
            let c_off = c_idx * hd;

            let c0 = load_sh_vec4(comp_kv, c_off + d0);
            let mut local_dot = vec4_dot(q0, c0);
            let c1 = if words_per_lane >= 2u32 {
                let cv = load_sh_vec4(comp_kv, c_off + d1);
                local_dot += vec4_dot(q1, cv);
                cv
            } else {
                Vector::<f32, Const<4>>::new(0.0f32)
            };
            let c2 = if words_per_lane == 4u32 {
                let cv = load_sh_vec4(comp_kv, c_off + d2);
                local_dot += vec4_dot(q2, cv);
                cv
            } else {
                Vector::<f32, Const<4>>::new(0.0f32)
            };
            let c3 = if words_per_lane == 4u32 {
                let cv = load_sh_vec4(comp_kv, c_off + d3);
                local_dot += vec4_dot(q3, cv);
                cv
            } else {
                Vector::<f32, Const<4>>::new(0.0f32)
            };

            let score = plane_sum(local_dot) * scale;
            let m_new = f32::max(m_i, score);
            let alpha = f32::exp(m_i - m_new);
            let p = f32::exp(score - m_new);
            let va = Vector::new(alpha);
            let vp = Vector::new(p);
            acc0 = fma(vp, c0, acc0 * va);
            if words_per_lane >= 2u32 {
                acc1 = fma(vp, c1, acc1 * va);
            }
            if words_per_lane == 4u32 {
                acc2 = fma(vp, c2, acc2 * va);
                acc3 = fma(vp, c3, acc3 * va);
            }
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
    }

    if direct_out {
        let inv_l = Vector::new(select(l_i > 0.0f32, 1.0f32 / l_i, 0.0f32));
        write_out_vec4(out, q_base + d0, acc0 * inv_l);
        if words_per_lane >= 2u32 {
            write_out_vec4(out, q_base + d1, acc1 * inv_l);
        }
        if words_per_lane == 4u32 {
            write_out_vec4(out, q_base + d2, acc2 * inv_l);
            write_out_vec4(out, q_base + d3, acc3 * inv_l);
        }
    } else {
        let bh = b * nh + h;
        let slot_base = (bh * n_splits + split_id) * (hd + 2usize);
        write_out_vec4(split_buf, slot_base + d0, acc0);
        if words_per_lane >= 2u32 {
            write_out_vec4(split_buf, slot_base + d1, acc1);
        }
        if words_per_lane == 4u32 {
            write_out_vec4(split_buf, slot_base + d2, acc2);
            write_out_vec4(split_buf, slot_base + d3, acc3);
        }
        if lane == 0usize {
            split_buf[slot_base + hd] = m_i;
            split_buf[slot_base + hd + 1usize] = l_i;
        }
    }
}

/// 2-head GQA Split-KV CSA2 FlashAttention kernel (`head_dim = 512`, `K == V` tied, Wave32).
/// Loads every local sliding-window `k_cache` row and every selected compressed `comp_kv` row
/// ONCE per 2 query heads (`2x` less KV bandwidth with ~82 VGPRs and zero register spills on
/// RDNA 3.5). Setting `has_comp = false` provides zero-overhead tied `K == V` GQA-2 attention for
/// full-window non-CSA2 DeepSeek layers (`0` duplicate V reads).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
pub(super) fn csa2_flash_attention_512_split_kv_gqa2_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    comp_kv: &[f32],
    sel_comp_ids: &[u32],
    sel_comp_counts: &[u32],
    sinks: &[f32],
    out: &mut [f32],
    split_buf: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    max_sel_comp: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] split_kv: u32,
    #[comptime] direct_out: bool,
    #[comptime] has_comp: bool,
) {
    let n_splits = split_kv as usize;
    let h0 = (CUBE_POS_X as usize) * 2usize;
    let h1 = h0 + 1usize;
    let split_id = CUBE_POS_Y as usize;
    let b = CUBE_POS_Z as usize;
    let lane = UNIT_POS_X as usize;
    let nh = n_heads as usize;
    let hd = 512usize;
    let bs = block_size as usize;
    let rstride = row_stride_u32 as usize;

    let d0 = lane * 4usize;
    let d1 = (lane + 32usize) * 4usize;
    let d2 = (lane + 64usize) * 4usize;
    let d3 = (lane + 96usize) * 4usize;

    let qb0 = (b * nh + h0) * hd;
    let qb1 = (b * nh + h1) * hd;

    let q0_0 = load_sh_vec4(q, qb0 + d0);
    let q0_1 = load_sh_vec4(q, qb0 + d1);
    let q0_2 = load_sh_vec4(q, qb0 + d2);
    let q0_3 = load_sh_vec4(q, qb0 + d3);
    let q1_0 = load_sh_vec4(q, qb1 + d0);
    let q1_1 = load_sh_vec4(q, qb1 + d1);
    let q1_2 = load_sh_vec4(q, qb1 + d2);
    let q1_3 = load_sh_vec4(q, qb1 + d3);

    let kv_len = (pos_start as usize) + b + 1usize;
    let win = window_size as usize;
    let t_start = if win > 0usize && kv_len > win {
        kv_len - win
    } else {
        0usize
    };
    let local_len = kv_len - t_start;
    let mut n_comp = 0usize;
    if comptime!(has_comp) {
        n_comp = sel_comp_counts[b] as usize;
    }
    let comp_sel_base = b * (max_sel_comp as usize);
    let total_len = local_len + n_comp;

    let chunk = total_len.div_ceil(n_splits);
    let idx_start = split_id * chunk;
    let idx_end_raw = idx_start + chunk;
    let idx_end = select(idx_end_raw < total_len, idx_end_raw, total_len);

    let mut m0 = f32::new(-1.0e30_f32);
    let mut l0 = f32::new(0.0f32);
    let mut m1 = f32::new(-1.0e30_f32);
    let mut l1 = f32::new(0.0f32);
    if has_sinks && split_id == 0usize {
        m0 = sinks[h0];
        l0 = f32::new(1.0f32);
        m1 = sinks[h1];
        l1 = f32::new(1.0f32);
    }

    let mut a0_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a0_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a0_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a0_3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_3 = Vector::<f32, Const<4>>::new(0.0f32);

    let in_sub = (d0 % 32usize) / 4usize;
    let q8_off0 = (d0 / 32usize) * 9usize;
    let q8_off1 = (d1 / 32usize) * 9usize;
    let q8_off2 = (d2 / 32usize) * 9usize;
    let q8_off3 = (d3 / 32usize) * 9usize;

    // 1. Local sliding window (`K == V` tied)
    let loc_end = select(idx_end < local_len, idx_end, local_len);
    if idx_start < loc_end {
        for idx in idx_start..loc_end {
            let t = t_start + idx;
            let blk_idx = t / bs;
            let slot = t % bs;
            let phys_blk = block_table[blk_idx] as usize;
            let row_base = (phys_blk * bs + slot) * rstride;

            let k0 = read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub, kv_q8);
            let k1 = read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub, kv_q8);
            let k2 = read_kv_vec4(k_cache, row_base, d2, q8_off2, in_sub, kv_q8);
            let k3 = read_kv_vec4(k_cache, row_base, d3, q8_off3, in_sub, kv_q8);

            let sc0 = plane_sum(
                vec4_dot(q0_0, k0) + vec4_dot(q0_1, k1) + vec4_dot(q0_2, k2) + vec4_dot(q0_3, k3),
            ) * scale;
            let sc1 = plane_sum(
                vec4_dot(q1_0, k0) + vec4_dot(q1_1, k1) + vec4_dot(q1_2, k2) + vec4_dot(q1_3, k3),
            ) * scale;

            let m0n = f32::max(m0, sc0);
            let al0 = f32::exp(m0 - m0n);
            let p0 = f32::exp(sc0 - m0n);
            let va0 = Vector::new(al0);
            let vp0 = Vector::new(p0);
            l0 = l0 * al0 + p0;
            m0 = m0n;

            let m1n = f32::max(m1, sc1);
            let al1 = f32::exp(m1 - m1n);
            let p1 = f32::exp(sc1 - m1n);
            let va1 = Vector::new(al1);
            let vp1 = Vector::new(p1);
            l1 = l1 * al1 + p1;
            m1 = m1n;

            a0_0 = fma(vp0, k0, a0_0 * va0);
            a0_1 = fma(vp0, k1, a0_1 * va0);
            a0_2 = fma(vp0, k2, a0_2 * va0);
            a0_3 = fma(vp0, k3, a0_3 * va0);
            a1_0 = fma(vp1, k0, a1_0 * va1);
            a1_1 = fma(vp1, k1, a1_1 * va1);
            a1_2 = fma(vp1, k2, a1_2 * va1);
            a1_3 = fma(vp1, k3, a1_3 * va1);
        }
    }

    // 2. Selected compressed KV latent rows (`comp_kv [c, 512]`, `K == V`)
    if comptime!(has_comp) {
        let comp_start = select(idx_start > local_len, idx_start, local_len);
        if comp_start < idx_end {
            for idx in comp_start..idx_end {
                let s = idx - local_len;
                let c_idx = sel_comp_ids[comp_sel_base + s] as usize;
                let c_off = c_idx * hd;

                let c0 = load_sh_vec4(comp_kv, c_off + d0);
                let c1 = load_sh_vec4(comp_kv, c_off + d1);
                let c2 = load_sh_vec4(comp_kv, c_off + d2);
                let c3 = load_sh_vec4(comp_kv, c_off + d3);

                let sc0 = plane_sum(
                    vec4_dot(q0_0, c0)
                        + vec4_dot(q0_1, c1)
                        + vec4_dot(q0_2, c2)
                        + vec4_dot(q0_3, c3),
                ) * scale;
                let sc1 = plane_sum(
                    vec4_dot(q1_0, c0)
                        + vec4_dot(q1_1, c1)
                        + vec4_dot(q1_2, c2)
                        + vec4_dot(q1_3, c3),
                ) * scale;

                let m0n = f32::max(m0, sc0);
                let al0 = f32::exp(m0 - m0n);
                let p0 = f32::exp(sc0 - m0n);
                let va0 = Vector::new(al0);
                let vp0 = Vector::new(p0);
                l0 = l0 * al0 + p0;
                m0 = m0n;

                let m1n = f32::max(m1, sc1);
                let al1 = f32::exp(m1 - m1n);
                let p1 = f32::exp(sc1 - m1n);
                let va1 = Vector::new(al1);
                let vp1 = Vector::new(p1);
                l1 = l1 * al1 + p1;
                m1 = m1n;

                a0_0 = fma(vp0, c0, a0_0 * va0);
                a0_1 = fma(vp0, c1, a0_1 * va0);
                a0_2 = fma(vp0, c2, a0_2 * va0);
                a0_3 = fma(vp0, c3, a0_3 * va0);
                a1_0 = fma(vp1, c0, a1_0 * va1);
                a1_1 = fma(vp1, c1, a1_1 * va1);
                a1_2 = fma(vp1, c2, a1_2 * va1);
                a1_3 = fma(vp1, c3, a1_3 * va1);
            }
        }
    }

    if direct_out {
        let i0 = Vector::new(select(l0 > 0.0f32, 1.0f32 / l0, 0.0f32));
        write_out_vec4(out, qb0 + d0, a0_0 * i0);
        write_out_vec4(out, qb0 + d1, a0_1 * i0);
        write_out_vec4(out, qb0 + d2, a0_2 * i0);
        write_out_vec4(out, qb0 + d3, a0_3 * i0);
        let i1 = Vector::new(select(l1 > 0.0f32, 1.0f32 / l1, 0.0f32));
        write_out_vec4(out, qb1 + d0, a1_0 * i1);
        write_out_vec4(out, qb1 + d1, a1_1 * i1);
        write_out_vec4(out, qb1 + d2, a1_2 * i1);
        write_out_vec4(out, qb1 + d3, a1_3 * i1);
    } else {
        let sb0 = ((b * nh + h0) * n_splits + split_id) * (hd + 2usize);
        write_out_vec4(split_buf, sb0 + d0, a0_0);
        write_out_vec4(split_buf, sb0 + d1, a0_1);
        write_out_vec4(split_buf, sb0 + d2, a0_2);
        write_out_vec4(split_buf, sb0 + d3, a0_3);
        let sb1 = ((b * nh + h1) * n_splits + split_id) * (hd + 2usize);
        write_out_vec4(split_buf, sb1 + d0, a1_0);
        write_out_vec4(split_buf, sb1 + d1, a1_1);
        write_out_vec4(split_buf, sb1 + d2, a1_2);
        write_out_vec4(split_buf, sb1 + d3, a1_3);
        if lane == 0usize {
            split_buf[sb0 + hd] = m0;
            split_buf[sb0 + hd + 1usize] = l0;
            split_buf[sb1 + hd] = m1;
            split_buf[sb1 + hd + 1usize] = l1;
        }
    }
}

/// Sparse Paged FlashAttention (shared by Qwen 4 QSA, DeepSeek V4.1 CSA2, and MiniMax M3.1 MSA).
///
/// `selected_pos` has layout `[batch, n_kv_heads_idx, max_selected]` (where `n_kv_heads_idx == 1`
/// when shared across all heads like QSA/CSA2, or `n_kv_heads` for per-GQA-head MSA).
/// `selected_counts` has layout `[batch * n_kv_heads_idx]`.
#[cube(launch_unchecked)]
pub(super) fn sparse_flash_attention_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    selected_pos: &[u32],
    selected_counts: &[u32],
    out: &mut [f32],
    n_heads: u32,
    n_kv_heads: u32,
    n_idx_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    max_selected: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let gqa_group = nh / nkv;
    let kv_h = h / gqa_group;
    let idx_h = if (n_idx_heads as usize) == 1usize {
        0usize
    } else {
        kv_h
    };
    let count_idx = b * (n_idx_heads as usize) + idx_h;
    let count = selected_counts[count_idx] as usize;
    let sel_base = count_idx * (max_selected as usize);

    let q_base = (b * nh + h) * hd;
    let d1 = tid + cdim;
    let q0 = if tid < hd { q[q_base + tid] } else { 0.0f32 };
    let q1 = if d1 < hd { q[q_base + d1] } else { 0.0f32 };

    let mut sh_planes = Shared::<[f32]>::new_slice(MAX_PLANES);
    let n_planes = cdim / (PLANE_DIM as usize);
    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
    }
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    for s in 0..count {
        let t = selected_pos[sel_base + s] as usize;
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let mut local_dot = 0.0f32;
        if tid < hd {
            local_dot += q0 * read_kv_elem(k_cache, row_base, tid, kv_q8);
        }
        if d1 < hd {
            local_dot += q1 * read_kv_elem(k_cache, row_base, d1, kv_q8);
        }
        let dot = cube_dot_reduce(local_dot, &mut sh_planes, n_planes);
        let score = dot * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        if tid < hd {
            let v0 = read_kv_elem(v_cache, row_base, tid, kv_q8);
            acc0 = acc0 * alpha + p * v0;
        }
        if d1 < hd {
            let v1 = read_kv_elem(v_cache, row_base, d1, kv_q8);
            acc1 = acc1 * alpha + p * v1;
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    if tid < hd {
        out[q_base + tid] = select(l_i > 0.0f32, acc0 / l_i, 0.0f32);
    }
    if d1 < hd {
        out[q_base + d1] = select(l_i > 0.0f32, acc1 / l_i, 0.0f32);
    }
}

/// Inkling 2 NoPE Relative-Position Bias Attention + Per-Query Learned Sink:
/// `score(pos_q, pos_k) = dot(Q, K) * scale + rel_logit(dist) - sink_logit[b, h]`
/// where `rel_bias` has shape `[rel_extent - 1, n_rel]` (or row `d = pos_q - pos_k`, `0` if `d >= rel_extent - 1`),
/// and softmax denominator includes a zero-sink `exp(0 - m)`.
#[cube(launch_unchecked)]
pub(super) fn relpos_flash_attention_kernel(
    q: &[f32],
    rel: &[f32],
    rel_bias: &[f32],
    sink_logits: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    n_rel: u32,
    rel_extent_m1: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] kv_q8: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let gqa_group = nh / nkv;
    let kv_h = h / gqa_group;
    let pos_q = (pos_start as usize) + b;
    let kv_len = pos_q + 1usize;
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };

    let q_base = (b * nh + h) * hd;
    let rel_base = (b * nh + h) * (n_rel as usize);
    let sink_bias = sink_logits[b * nh + h];
    let d1 = tid + cdim;
    let q0 = if tid < hd { q[q_base + tid] } else { 0.0f32 };
    let q1 = if d1 < hd { q[q_base + d1] } else { 0.0f32 };

    let mut sh_planes = Shared::<[f32]>::new_slice(MAX_PLANES);
    let n_planes = cdim / (PLANE_DIM as usize);
    // Zero sink term: virtual logit = 0.0 with value = 0.0 -> m_i = 0.0, l_i = 1.0
    let mut m_i = 0.0f32;
    let mut l_i = 1.0f32;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    for t in t_start..kv_len {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let mut local_dot = 0.0f32;
        if tid < hd {
            local_dot += q0 * read_kv_elem(k_cache, row_base, tid, kv_q8);
        }
        if d1 < hd {
            local_dot += q1 * read_kv_elem(k_cache, row_base, d1, kv_q8);
        }
        let dot = cube_dot_reduce(local_dot, &mut sh_planes, n_planes);
        let dist = pos_q - t;
        let mut rel_term = 0.0f32;
        if dist < (rel_extent_m1 as usize) {
            let bias_row = dist * (n_rel as usize);
            for r in 0..(n_rel as usize) {
                rel_term += rel[rel_base + r] * rel_bias[bias_row + r];
            }
        }
        let score = dot * scale + rel_term - sink_bias;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        if tid < hd {
            let v0 = read_kv_elem(v_cache, row_base, tid, kv_q8);
            acc0 = acc0 * alpha + p * v0;
        }
        if d1 < hd {
            let v1 = read_kv_elem(v_cache, row_base, d1, kv_q8);
            acc1 = acc1 * alpha + p * v1;
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    if tid < hd {
        out[q_base + tid] = acc0 / l_i;
    }
    if d1 < hd {
        out[q_base + d1] = acc1 / l_i;
    }
}

/// Pass 1 of Split-KV RelPos FlashDecoding (`batch == 1`, Wave32, `head_dim in {128, 256, 512}`).
/// Parallelizes both `Q·K` and `rel · rel_bias` across lanes with zero `sync_cube()` barriers
/// and preserves the exact zero-sink virtual logit (`0.0`) via `split_id == 0`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn relpos_flash_attention_split_kv_kernel(
    q: &[f32],
    rel: &[f32],
    rel_bias: &[f32],
    sink_logits: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    split_buf: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    n_rel: u32,
    rel_extent_m1: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] kv_q8: bool,
    #[comptime] words_per_lane: u32,
    #[comptime] split_kv: u32,
) {
    let split_kv_u = comptime!(split_kv as usize);
    let h = CUBE_POS_X as usize;
    let split_id = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let pos_q = pos_start as usize;
    let kv_len = pos_q + 1usize;
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };
    let total_len = kv_len - t_start;
    let chunk = total_len.div_ceil(split_kv_u);
    let s_start = t_start + split_id * chunk;
    let s_end_raw = s_start + chunk;
    let s_end = select(s_end_raw < kv_len, s_end_raw, kv_len);

    let q_base = h * hd;
    let pd = CUBE_DIM_X as usize;
    let d0 = lane * 4usize;
    let mut qv0 = Vector::<f32, Const<4>>::empty();
    qv0.insert(0usize, q[q_base + d0]);
    qv0.insert(1usize, q[q_base + d0 + 1usize]);
    qv0.insert(2usize, q[q_base + d0 + 2usize]);
    qv0.insert(3usize, q[q_base + d0 + 3usize]);

    let d1 = (lane + pd) * 4usize;
    let mut qv1 = Vector::<f32, Const<4>>::new(0.0f32);
    if words_per_lane >= 2u32 {
        qv1.insert(0usize, q[q_base + d1]);
        qv1.insert(1usize, q[q_base + d1 + 1usize]);
        qv1.insert(2usize, q[q_base + d1 + 2usize]);
        qv1.insert(3usize, q[q_base + d1 + 3usize]);
    }
    let d2 = (lane + pd * 2usize) * 4usize;
    let d3 = (lane + pd * 3usize) * 4usize;
    let mut qv2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut qv3 = Vector::<f32, Const<4>>::new(0.0f32);
    if words_per_lane == 4u32 {
        qv2.insert(0usize, q[q_base + d2]);
        qv2.insert(1usize, q[q_base + d2 + 1usize]);
        qv2.insert(2usize, q[q_base + d2 + 2usize]);
        qv2.insert(3usize, q[q_base + d2 + 3usize]);
        qv3.insert(0usize, q[q_base + d3]);
        qv3.insert(1usize, q[q_base + d3 + 1usize]);
        qv3.insert(2usize, q[q_base + d3 + 2usize]);
        qv3.insert(3usize, q[q_base + d3 + 3usize]);
    }

    let rel_base = h * (n_rel as usize);
    let sink_bias = sink_logits[h];
    // Zero sink term: virtual logit = 0.0 with value = 0.0 accounted for once on split_id == 0.
    let mut m_i = select(split_id == 0usize, 0.0f32, -1.0e30_f32);
    let mut l_i = select(split_id == 0usize, 1.0f32, 0.0f32);
    let mut acc0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc3 = Vector::<f32, Const<4>>::new(0.0f32);

    let sub0 = d0 / 32usize;
    let in_sub_w0 = (d0 % 32usize) / 4usize;
    let q8_off0 = sub0 * 9usize;
    let sub1 = d1 / 32usize;
    let in_sub_w1 = (d1 % 32usize) / 4usize;
    let q8_off1 = sub1 * 9usize;
    let sub2 = d2 / 32usize;
    let in_sub_w2 = (d2 % 32usize) / 4usize;
    let q8_off2 = sub2 * 9usize;
    let sub3 = d3 / 32usize;
    let in_sub_w3 = (d3 % 32usize) / 4usize;
    let q8_off3 = sub3 * 9usize;

    if s_start < s_end {
        for t in s_start..s_end {
            let blk_idx = t / (block_size as usize);
            let slot = t % (block_size as usize);
            let phys_blk = block_table[blk_idx] as usize;
            let row_base = ((phys_blk * (block_size as usize) + slot) * nkv + kv_h)
                * (row_stride_u32 as usize);

            let kd0 = qv0 * read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
            let mut local_dot = kd0.extract(0usize)
                + kd0.extract(1usize)
                + kd0.extract(2usize)
                + kd0.extract(3usize);
            if words_per_lane >= 2u32 {
                let kd1 = qv1 * read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
                local_dot += kd1.extract(0usize)
                    + kd1.extract(1usize)
                    + kd1.extract(2usize)
                    + kd1.extract(3usize);
            }
            if words_per_lane == 4u32 {
                let kd2 = qv2 * read_kv_vec4(k_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8);
                let kd3 = qv3 * read_kv_vec4(k_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8);
                local_dot += kd2.extract(0usize)
                    + kd2.extract(1usize)
                    + kd2.extract(2usize)
                    + kd2.extract(3usize)
                    + kd3.extract(0usize)
                    + kd3.extract(1usize)
                    + kd3.extract(2usize)
                    + kd3.extract(3usize);
            }

            let dist = pos_q - t;
            let mut rel_local = 0.0f32;
            if dist < (rel_extent_m1 as usize) {
                let bias_row = dist * (n_rel as usize);
                let mut r = lane;
                while r < (n_rel as usize) {
                    rel_local += rel[rel_base + r] * rel_bias[bias_row + r];
                    r += pd;
                }
            }
            let score = plane_sum(local_dot * scale + rel_local) - sink_bias;
            let m_new = f32::max(m_i, score);
            let alpha = f32::exp(m_i - m_new);
            let p = f32::exp(score - m_new);
            let va = Vector::new(alpha);
            let vp = Vector::new(p);

            acc0 = fma(
                vp,
                read_kv_vec4(v_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8),
                acc0 * va,
            );
            if words_per_lane >= 2u32 {
                acc1 = fma(
                    vp,
                    read_kv_vec4(v_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8),
                    acc1 * va,
                );
            }
            if words_per_lane == 4u32 {
                acc2 = fma(
                    vp,
                    read_kv_vec4(v_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8),
                    acc2 * va,
                );
                acc3 = fma(
                    vp,
                    read_kv_vec4(v_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8),
                    acc3 * va,
                );
            }
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
    }

    let split_stride = hd + 2usize;
    let slot_base = (h * split_kv_u + split_id) * split_stride;
    split_buf[slot_base + d0] = acc0.extract(0usize);
    split_buf[slot_base + d0 + 1usize] = acc0.extract(1usize);
    split_buf[slot_base + d0 + 2usize] = acc0.extract(2usize);
    split_buf[slot_base + d0 + 3usize] = acc0.extract(3usize);
    if words_per_lane >= 2u32 {
        split_buf[slot_base + d1] = acc1.extract(0usize);
        split_buf[slot_base + d1 + 1usize] = acc1.extract(1usize);
        split_buf[slot_base + d1 + 2usize] = acc1.extract(2usize);
        split_buf[slot_base + d1 + 3usize] = acc1.extract(3usize);
    }
    if words_per_lane == 4u32 {
        split_buf[slot_base + d2] = acc2.extract(0usize);
        split_buf[slot_base + d2 + 1usize] = acc2.extract(1usize);
        split_buf[slot_base + d2 + 2usize] = acc2.extract(2usize);
        split_buf[slot_base + d2 + 3usize] = acc2.extract(3usize);
        split_buf[slot_base + d3] = acc3.extract(0usize);
        split_buf[slot_base + d3 + 1usize] = acc3.extract(1usize);
        split_buf[slot_base + d3 + 2usize] = acc3.extract(2usize);
        split_buf[slot_base + d3 + 3usize] = acc3.extract(3usize);
    }
    if lane == 0usize {
        split_buf[slot_base + hd] = m_i;
        split_buf[slot_base + hd + 1usize] = l_i;
    }
}

/// Pass 1 of Split-KV RelPos FlashDecoding (`batch == 1`, Wave32, `head_dim == 64` or `32`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn relpos_flash_attention_split_kv_narrow_kernel(
    q: &[f32],
    rel: &[f32],
    rel_bias: &[f32],
    sink_logits: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    split_buf: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    n_rel: u32,
    rel_extent_m1: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] kv_q8: bool,
    #[comptime] elems_per_lane: u32,
    #[comptime] split_kv: u32,
) {
    let split_kv_u = comptime!(split_kv as usize);
    let h = CUBE_POS_X as usize;
    let split_id = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let pos_q = pos_start as usize;
    let kv_len = pos_q + 1usize;
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };
    let total_len = kv_len - t_start;
    let chunk = total_len.div_ceil(split_kv_u);
    let s_start = t_start + split_id * chunk;
    let s_end_raw = s_start + chunk;
    let s_end = select(s_end_raw < kv_len, s_end_raw, kv_len);

    let pd = CUBE_DIM_X as usize;
    let d0 = if elems_per_lane == 2u32 {
        lane * 2usize
    } else {
        lane
    };
    let q_base = h * hd;
    let q0 = q[q_base + d0];
    let q1 = if elems_per_lane == 2u32 {
        q[q_base + d0 + 1usize]
    } else {
        f32::new(0.0f32)
    };

    let rel_base = h * (n_rel as usize);
    let sink_bias = sink_logits[h];
    let mut m_i = select(split_id == 0usize, 0.0f32, -1.0e30_f32);
    let mut l_i = select(split_id == 0usize, 1.0f32, 0.0f32);
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if s_start < s_end {
        for t in s_start..s_end {
            let blk_idx = t / (block_size as usize);
            let slot = t % (block_size as usize);
            let phys_blk = block_table[blk_idx] as usize;
            let row_base = ((phys_blk * (block_size as usize) + slot) * nkv + kv_h)
                * (row_stride_u32 as usize);

            let mut local_dot = q0 * read_kv_elem(k_cache, row_base, d0, kv_q8);
            if elems_per_lane == 2u32 {
                local_dot += q1 * read_kv_elem(k_cache, row_base, d0 + 1usize, kv_q8);
            }

            let dist = pos_q - t;
            let mut rel_local = 0.0f32;
            if dist < (rel_extent_m1 as usize) {
                let bias_row = dist * (n_rel as usize);
                let mut r = lane;
                while r < (n_rel as usize) {
                    rel_local += rel[rel_base + r] * rel_bias[bias_row + r];
                    r += pd;
                }
            }
            let score = plane_sum(local_dot * scale + rel_local) - sink_bias;
            let m_new = f32::max(m_i, score);
            let alpha = f32::exp(m_i - m_new);
            let p = f32::exp(score - m_new);

            acc0 = fma(p, read_kv_elem(v_cache, row_base, d0, kv_q8), acc0 * alpha);
            if elems_per_lane == 2u32 {
                acc1 = fma(
                    p,
                    read_kv_elem(v_cache, row_base, d0 + 1usize, kv_q8),
                    acc1 * alpha,
                );
            }
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
    }

    let split_stride = hd + 2usize;
    let slot_base = (h * split_kv_u + split_id) * split_stride;
    split_buf[slot_base + d0] = acc0;
    if elems_per_lane == 2u32 {
        split_buf[slot_base + d0 + 1usize] = acc1;
    }
    if lane == 0usize {
        split_buf[slot_base + hd] = m_i;
        split_buf[slot_base + hd + 1usize] = l_i;
    }
}

/// Zero-barrier Wave32 single-plane RelPos FlashAttention (`batch >= 1`, `head_dim in {128, 256, 512}`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn relpos_flash_attention_plane_kernel(
    q: &[f32],
    rel: &[f32],
    rel_bias: &[f32],
    sink_logits: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    n_rel: u32,
    rel_extent_m1: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] kv_q8: bool,
    #[comptime] words_per_lane: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let pd = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let pos_q = (pos_start as usize) + b;
    let kv_len = pos_q + 1usize;
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };

    let q_base = (b * nh + h) * hd;
    let d0 = lane * 4usize;
    let mut qv0 = Vector::<f32, Const<4>>::empty();
    qv0.insert(0usize, q[q_base + d0]);
    qv0.insert(1usize, q[q_base + d0 + 1usize]);
    qv0.insert(2usize, q[q_base + d0 + 2usize]);
    qv0.insert(3usize, q[q_base + d0 + 3usize]);

    let d1 = (lane + pd) * 4usize;
    let mut qv1 = Vector::<f32, Const<4>>::new(0.0f32);
    if words_per_lane >= 2u32 {
        qv1.insert(0usize, q[q_base + d1]);
        qv1.insert(1usize, q[q_base + d1 + 1usize]);
        qv1.insert(2usize, q[q_base + d1 + 2usize]);
        qv1.insert(3usize, q[q_base + d1 + 3usize]);
    }
    let d2 = (lane + pd * 2usize) * 4usize;
    let d3 = (lane + pd * 3usize) * 4usize;
    let mut qv2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut qv3 = Vector::<f32, Const<4>>::new(0.0f32);
    if words_per_lane == 4u32 {
        qv2.insert(0usize, q[q_base + d2]);
        qv2.insert(1usize, q[q_base + d2 + 1usize]);
        qv2.insert(2usize, q[q_base + d2 + 2usize]);
        qv2.insert(3usize, q[q_base + d2 + 3usize]);
        qv3.insert(0usize, q[q_base + d3]);
        qv3.insert(1usize, q[q_base + d3 + 1usize]);
        qv3.insert(2usize, q[q_base + d3 + 2usize]);
        qv3.insert(3usize, q[q_base + d3 + 3usize]);
    }

    let rel_base = (b * nh + h) * (n_rel as usize);
    let sink_bias = sink_logits[b * nh + h];
    let mut m_i = 0.0f32;
    let mut l_i = 1.0f32;
    let mut acc0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc3 = Vector::<f32, Const<4>>::new(0.0f32);

    let sub0 = d0 / 32usize;
    let in_sub_w0 = (d0 % 32usize) / 4usize;
    let q8_off0 = sub0 * 9usize;
    let sub1 = d1 / 32usize;
    let in_sub_w1 = (d1 % 32usize) / 4usize;
    let q8_off1 = sub1 * 9usize;
    let sub2 = d2 / 32usize;
    let in_sub_w2 = (d2 % 32usize) / 4usize;
    let q8_off2 = sub2 * 9usize;
    let sub3 = d3 / 32usize;
    let in_sub_w3 = (d3 % 32usize) / 4usize;
    let q8_off3 = sub3 * 9usize;

    for t in t_start..kv_len {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let kd0 = qv0 * read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
        let mut local_dot =
            kd0.extract(0usize) + kd0.extract(1usize) + kd0.extract(2usize) + kd0.extract(3usize);
        if words_per_lane >= 2u32 {
            let kd1 = qv1 * read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
            local_dot += kd1.extract(0usize)
                + kd1.extract(1usize)
                + kd1.extract(2usize)
                + kd1.extract(3usize);
        }
        if words_per_lane == 4u32 {
            let kd2 = qv2 * read_kv_vec4(k_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8);
            let kd3 = qv3 * read_kv_vec4(k_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8);
            local_dot += kd2.extract(0usize)
                + kd2.extract(1usize)
                + kd2.extract(2usize)
                + kd2.extract(3usize)
                + kd3.extract(0usize)
                + kd3.extract(1usize)
                + kd3.extract(2usize)
                + kd3.extract(3usize);
        }

        let dist = pos_q - t;
        let mut rel_local = 0.0f32;
        if dist < (rel_extent_m1 as usize) {
            let bias_row = dist * (n_rel as usize);
            let mut r = lane;
            while r < (n_rel as usize) {
                rel_local += rel[rel_base + r] * rel_bias[bias_row + r];
                r += pd;
            }
        }
        let score = plane_sum(local_dot * scale + rel_local) - sink_bias;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);
        let va = Vector::new(alpha);
        let vp = Vector::new(p);

        acc0 = fma(
            vp,
            read_kv_vec4(v_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8),
            acc0 * va,
        );
        if words_per_lane >= 2u32 {
            acc1 = fma(
                vp,
                read_kv_vec4(v_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8),
                acc1 * va,
            );
        }
        if words_per_lane == 4u32 {
            acc2 = fma(
                vp,
                read_kv_vec4(v_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8),
                acc2 * va,
            );
            acc3 = fma(
                vp,
                read_kv_vec4(v_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8),
                acc3 * va,
            );
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    let inv_l = Vector::new(1.0f32 / l_i);
    let r0 = acc0 * inv_l;
    out[q_base + d0] = r0.extract(0usize);
    out[q_base + d0 + 1usize] = r0.extract(1usize);
    out[q_base + d0 + 2usize] = r0.extract(2usize);
    out[q_base + d0 + 3usize] = r0.extract(3usize);
    if words_per_lane >= 2u32 {
        let r1 = acc1 * inv_l;
        out[q_base + d1] = r1.extract(0usize);
        out[q_base + d1 + 1usize] = r1.extract(1usize);
        out[q_base + d1 + 2usize] = r1.extract(2usize);
        out[q_base + d1 + 3usize] = r1.extract(3usize);
    }
    if words_per_lane == 4u32 {
        let r2 = acc2 * inv_l;
        let r3 = acc3 * inv_l;
        out[q_base + d2] = r2.extract(0usize);
        out[q_base + d2 + 1usize] = r2.extract(1usize);
        out[q_base + d2 + 2usize] = r2.extract(2usize);
        out[q_base + d2 + 3usize] = r2.extract(3usize);
        out[q_base + d3] = r3.extract(0usize);
        out[q_base + d3 + 1usize] = r3.extract(1usize);
        out[q_base + d3 + 2usize] = r3.extract(2usize);
        out[q_base + d3 + 3usize] = r3.extract(3usize);
    }
}

/// Zero-barrier Wave32 single-plane RelPos FlashAttention (`batch >= 1`, `head_dim in {32, 64}`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn relpos_flash_attention_plane_narrow_kernel(
    q: &[f32],
    rel: &[f32],
    rel_bias: &[f32],
    sink_logits: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    n_rel: u32,
    rel_extent_m1: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] kv_q8: bool,
    #[comptime] elems_per_lane: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let pd = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let pos_q = (pos_start as usize) + b;
    let kv_len = pos_q + 1usize;
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };

    let d0 = if elems_per_lane == 2u32 {
        lane * 2usize
    } else {
        lane
    };
    let q_base = (b * nh + h) * hd;
    let q0 = q[q_base + d0];
    let q1 = if elems_per_lane == 2u32 {
        q[q_base + d0 + 1usize]
    } else {
        f32::new(0.0f32)
    };

    let rel_base = (b * nh + h) * (n_rel as usize);
    let sink_bias = sink_logits[b * nh + h];
    let mut m_i = 0.0f32;
    let mut l_i = 1.0f32;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    for t in t_start..kv_len {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let mut local_dot = q0 * read_kv_elem(k_cache, row_base, d0, kv_q8);
        if elems_per_lane == 2u32 {
            local_dot += q1 * read_kv_elem(k_cache, row_base, d0 + 1usize, kv_q8);
        }

        let dist = pos_q - t;
        let mut rel_local = 0.0f32;
        if dist < (rel_extent_m1 as usize) {
            let bias_row = dist * (n_rel as usize);
            let mut r = lane;
            while r < (n_rel as usize) {
                rel_local += rel[rel_base + r] * rel_bias[bias_row + r];
                r += pd;
            }
        }
        let score = plane_sum(local_dot * scale + rel_local) - sink_bias;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        acc0 = fma(p, read_kv_elem(v_cache, row_base, d0, kv_q8), acc0 * alpha);
        if elems_per_lane == 2u32 {
            acc1 = fma(
                p,
                read_kv_elem(v_cache, row_base, d0 + 1usize, kv_q8),
                acc1 * alpha,
            );
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    let inv_l = 1.0f32 / l_i;
    out[q_base + d0] = acc0 * inv_l;
    if elems_per_lane == 2u32 {
        out[q_base + d0 + 1usize] = acc1 * inv_l;
    }
}

/// Barrier-free wave-64 sparse FlashAttention (`head_dim = 256`, 4 planes per WG, 4 dims/lane).
/// Avoids shared memory and workgroup barriers by reducing QK dot products with `plane_sum`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn sparse_flash_attention_plane256_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    selected_pos: &[u32],
    selected_counts: &[u32],
    out: &mut [f32],
    n_heads: u32,
    n_kv_heads: u32,
    n_idx_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    max_selected: u32,
    scale: f32,
    batch: u32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
) {
    let n_planes = (CUBE_DIM_X as usize) / 64usize;
    let pair_idx = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let nh = n_heads as usize;
    let total_pairs = (batch as usize) * nh;
    let valid = pair_idx < total_pairs;

    let b = if valid { pair_idx / nh } else { 0usize };
    let h = if valid { pair_idx % nh } else { 0usize };
    let lane = UNIT_POS_PLANE as usize;
    let hd = head_dim as usize;
    let nkv = n_kv_heads as usize;
    let gqa_group = nh / nkv;
    let kv_h = h / gqa_group;
    let idx_h = if (n_idx_heads as usize) == 1usize {
        0usize
    } else {
        kv_h
    };
    let count_idx = b * (n_idx_heads as usize) + idx_h;
    let count = if valid {
        selected_counts[count_idx] as usize
    } else {
        0usize
    };
    let sel_base = count_idx * (max_selected as usize);

    let d0 = lane;
    let d1 = lane + 64usize;
    let d2 = lane + 128usize;
    let d3 = lane + 192usize;

    let q_base = (b * nh + h) * hd;
    let q0 = if valid { q[q_base + d0] } else { 0.0f32 };
    let q1 = if valid { q[q_base + d1] } else { 0.0f32 };
    let q2 = if valid { q[q_base + d2] } else { 0.0f32 };
    let q3 = if valid { q[q_base + d3] } else { 0.0f32 };

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks && valid {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
    }
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    for s in 0..count {
        let t = selected_pos[sel_base + s] as usize;
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let local_dot = q0 * read_kv_elem(k_cache, row_base, d0, kv_q8)
            + q1 * read_kv_elem(k_cache, row_base, d1, kv_q8)
            + q2 * read_kv_elem(k_cache, row_base, d2, kv_q8)
            + q3 * read_kv_elem(k_cache, row_base, d3, kv_q8);
        let dot = plane_sum(local_dot);
        let score = dot * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        acc0 = acc0 * alpha + p * read_kv_elem(v_cache, row_base, d0, kv_q8);
        acc1 = acc1 * alpha + p * read_kv_elem(v_cache, row_base, d1, kv_q8);
        acc2 = acc2 * alpha + p * read_kv_elem(v_cache, row_base, d2, kv_q8);
        acc3 = acc3 * alpha + p * read_kv_elem(v_cache, row_base, d3, kv_q8);
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    if valid {
        let inv_l = select(l_i > 0.0f32, 1.0f32 / l_i, 0.0f32);
        out[q_base + d0] = acc0 * inv_l;
        out[q_base + d1] = acc1 * inv_l;
        out[q_base + d2] = acc2 * inv_l;
        out[q_base + d3] = acc3 * inv_l;
    }
}

/// Sparse 4-head GQA Split-KV Flash-Decoding (`words_per_lane <= 4`, Wave32, `batch == 1`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
pub(super) fn sparse_flash_attention_split_kv_gqa4_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    selected_pos: &[u32],
    selected_counts: &[u32],
    split_buf: &mut [f32],
    n_heads: u32,
    n_kv_heads: u32,
    n_idx_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    max_selected: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] words_per_lane: u32,
    #[comptime] split_kv: u32,
) {
    let n_splits = split_kv as usize;
    let h0 = (CUBE_POS_X as usize) * 4usize;
    let h1 = h0 + 1usize;
    let h2 = h0 + 2usize;
    let h3 = h0 + 3usize;
    let split_id = CUBE_POS_Y as usize;
    let b = CUBE_POS_Z as usize;
    let lane = UNIT_POS_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h0 / (nh / nkv);
    let idx_h = if (n_idx_heads as usize) == 1usize {
        0usize
    } else {
        kv_h
    };
    let count_idx = b * (n_idx_heads as usize) + idx_h;
    let count = selected_counts[count_idx] as usize;
    let sel_base = count_idx * (max_selected as usize);
    let chunk = count.div_ceil(n_splits);
    let s_start = split_id * chunk;
    let s_end_raw = s_start + chunk;
    let s_end = select(s_end_raw < count, s_end_raw, count);

    let pd = CUBE_DIM_X as usize;
    let d0 = lane * 4usize;
    let d1 = (lane + pd) * 4usize;
    let d2 = (lane + pd * 2usize) * 4usize;
    let d3 = (lane + pd * 3usize) * 4usize;

    let q_b0 = (b * nh + h0) * hd;
    let q_b1 = (b * nh + h1) * hd;
    let q_b2 = (b * nh + h2) * hd;
    let q_b3 = (b * nh + h3) * hd;

    let q0_0 = load_sh_vec4(q, q_b0 + d0);
    let q1_0 = load_sh_vec4(q, q_b1 + d0);
    let q2_0 = load_sh_vec4(q, q_b2 + d0);
    let q3_0 = load_sh_vec4(q, q_b3 + d0);
    let mut q0_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut q1_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut q2_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut q3_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut q0_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut q1_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut q2_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut q3_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut q0_3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut q1_3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut q2_3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut q3_3 = Vector::<f32, Const<4>>::new(0.0f32);
    if words_per_lane >= 2u32 {
        q0_1 = load_sh_vec4(q, q_b0 + d1);
        q1_1 = load_sh_vec4(q, q_b1 + d1);
        q2_1 = load_sh_vec4(q, q_b2 + d1);
        q3_1 = load_sh_vec4(q, q_b3 + d1);
    }
    if words_per_lane == 4u32 {
        q0_2 = load_sh_vec4(q, q_b0 + d2);
        q1_2 = load_sh_vec4(q, q_b1 + d2);
        q2_2 = load_sh_vec4(q, q_b2 + d2);
        q3_2 = load_sh_vec4(q, q_b3 + d2);
        q0_3 = load_sh_vec4(q, q_b0 + d3);
        q1_3 = load_sh_vec4(q, q_b1 + d3);
        q2_3 = load_sh_vec4(q, q_b2 + d3);
        q3_3 = load_sh_vec4(q, q_b3 + d3);
    }

    let mut m0 = f32::new(-1.0e30_f32);
    let mut l0 = f32::new(0.0f32);
    let mut m1 = f32::new(-1.0e30_f32);
    let mut l1 = f32::new(0.0f32);
    let mut m2 = f32::new(-1.0e30_f32);
    let mut l2 = f32::new(0.0f32);
    let mut m3 = f32::new(-1.0e30_f32);
    let mut l3 = f32::new(0.0f32);
    if has_sinks && split_id == 0usize {
        m0 = sinks[h0];
        l0 = f32::new(1.0f32);
        m1 = sinks[h1];
        l1 = f32::new(1.0f32);
        m2 = sinks[h2];
        l2 = f32::new(1.0f32);
        m3 = sinks[h3];
        l3 = f32::new(1.0f32);
    }

    let mut a0_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a2_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a3_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a0_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a2_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a3_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a0_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a2_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a3_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a0_3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a2_3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a3_3 = Vector::<f32, Const<4>>::new(0.0f32);

    let sub0 = d0 / 32usize;
    let in_sub_w0 = (d0 % 32usize) / 4usize;
    let q8_off0 = sub0 * 9usize;
    let sub1 = d1 / 32usize;
    let in_sub_w1 = (d1 % 32usize) / 4usize;
    let q8_off1 = sub1 * 9usize;
    let sub2 = d2 / 32usize;
    let in_sub_w2 = (d2 % 32usize) / 4usize;
    let q8_off2 = sub2 * 9usize;
    let sub3 = d3 / 32usize;
    let in_sub_w3 = (d3 % 32usize) / 4usize;
    let q8_off3 = sub3 * 9usize;

    if s_start < s_end {
        for s in s_start..s_end {
            let t = selected_pos[sel_base + s] as usize;
            let blk_idx = t / (block_size as usize);
            let slot = t % (block_size as usize);
            let phys_blk = block_table[blk_idx] as usize;
            let row_base = ((phys_blk * (block_size as usize) + slot) * nkv + kv_h)
                * (row_stride_u32 as usize);

            let k0 = read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
            let mut dot0 = vec4_dot(q0_0, k0);
            let mut dot1 = vec4_dot(q1_0, k0);
            let mut dot2 = vec4_dot(q2_0, k0);
            let mut dot3 = vec4_dot(q3_0, k0);
            if words_per_lane >= 2u32 {
                let k1 = read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
                dot0 += vec4_dot(q0_1, k1);
                dot1 += vec4_dot(q1_1, k1);
                dot2 += vec4_dot(q2_1, k1);
                dot3 += vec4_dot(q3_1, k1);
            }
            if words_per_lane == 4u32 {
                let k2 = read_kv_vec4(k_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8);
                let k3 = read_kv_vec4(k_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8);
                dot0 += vec4_dot(q0_2, k2) + vec4_dot(q0_3, k3);
                dot1 += vec4_dot(q1_2, k2) + vec4_dot(q1_3, k3);
                dot2 += vec4_dot(q2_2, k2) + vec4_dot(q2_3, k3);
                dot3 += vec4_dot(q3_2, k2) + vec4_dot(q3_3, k3);
            }

            let sc0 = plane_sum(dot0) * scale;
            let sc1 = plane_sum(dot1) * scale;
            let sc2 = plane_sum(dot2) * scale;
            let sc3 = plane_sum(dot3) * scale;

            let m0n = f32::max(m0, sc0);
            let al0 = f32::exp(m0 - m0n);
            let p0 = f32::exp(sc0 - m0n);
            let va0 = Vector::new(al0);
            let vp0 = Vector::new(p0);

            let m1n = f32::max(m1, sc1);
            let al1 = f32::exp(m1 - m1n);
            let p1 = f32::exp(sc1 - m1n);
            let va1 = Vector::new(al1);
            let vp1 = Vector::new(p1);

            let m2n = f32::max(m2, sc2);
            let al2 = f32::exp(m2 - m2n);
            let p2 = f32::exp(sc2 - m2n);
            let va2 = Vector::new(al2);
            let vp2 = Vector::new(p2);

            let m3n = f32::max(m3, sc3);
            let al3 = f32::exp(m3 - m3n);
            let p3 = f32::exp(sc3 - m3n);
            let va3 = Vector::new(al3);
            let vp3 = Vector::new(p3);

            let v0 = read_kv_vec4(v_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
            a0_0 = fma(vp0, v0, a0_0 * va0);
            a1_0 = fma(vp1, v0, a1_0 * va1);
            a2_0 = fma(vp2, v0, a2_0 * va2);
            a3_0 = fma(vp3, v0, a3_0 * va3);
            if words_per_lane >= 2u32 {
                let v1 = read_kv_vec4(v_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
                a0_1 = fma(vp0, v1, a0_1 * va0);
                a1_1 = fma(vp1, v1, a1_1 * va1);
                a2_1 = fma(vp2, v1, a2_1 * va2);
                a3_1 = fma(vp3, v1, a3_1 * va3);
            }
            if words_per_lane == 4u32 {
                let v2 = read_kv_vec4(v_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8);
                let v3 = read_kv_vec4(v_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8);
                a0_2 = fma(vp0, v2, a0_2 * va0);
                a1_2 = fma(vp1, v2, a1_2 * va1);
                a2_2 = fma(vp2, v2, a2_2 * va2);
                a3_2 = fma(vp3, v2, a3_2 * va3);
                a0_3 = fma(vp0, v3, a0_3 * va0);
                a1_3 = fma(vp1, v3, a1_3 * va1);
                a2_3 = fma(vp2, v3, a2_3 * va2);
                a3_3 = fma(vp3, v3, a3_3 * va3);
            }
            l0 = l0 * al0 + p0;
            m0 = m0n;
            l1 = l1 * al1 + p1;
            m1 = m1n;
            l2 = l2 * al2 + p2;
            m2 = m2n;
            l3 = l3 * al3 + p3;
            m3 = m3n;
        }
    }

    let split_stride = hd + 2usize;
    let sl0 = ((b * nh + h0) * n_splits + split_id) * split_stride;
    let sl1 = ((b * nh + h1) * n_splits + split_id) * split_stride;
    let sl2 = ((b * nh + h2) * n_splits + split_id) * split_stride;
    let sl3 = ((b * nh + h3) * n_splits + split_id) * split_stride;

    store_sh_vec4(split_buf, sl0 + d0, a0_0);
    store_sh_vec4(split_buf, sl1 + d0, a1_0);
    store_sh_vec4(split_buf, sl2 + d0, a2_0);
    store_sh_vec4(split_buf, sl3 + d0, a3_0);
    if words_per_lane >= 2u32 {
        store_sh_vec4(split_buf, sl0 + d1, a0_1);
        store_sh_vec4(split_buf, sl1 + d1, a1_1);
        store_sh_vec4(split_buf, sl2 + d1, a2_1);
        store_sh_vec4(split_buf, sl3 + d1, a3_1);
    }
    if words_per_lane == 4u32 {
        store_sh_vec4(split_buf, sl0 + d2, a0_2);
        store_sh_vec4(split_buf, sl1 + d2, a1_2);
        store_sh_vec4(split_buf, sl2 + d2, a2_2);
        store_sh_vec4(split_buf, sl3 + d2, a3_2);
        store_sh_vec4(split_buf, sl0 + d3, a0_3);
        store_sh_vec4(split_buf, sl1 + d3, a1_3);
        store_sh_vec4(split_buf, sl2 + d3, a2_3);
        store_sh_vec4(split_buf, sl3 + d3, a3_3);
    }
    if lane == 0usize {
        split_buf[sl0 + hd] = m0;
        split_buf[sl0 + hd + 1usize] = l0;
        split_buf[sl1 + hd] = m1;
        split_buf[sl1 + hd + 1usize] = l1;
        split_buf[sl2 + hd] = m2;
        split_buf[sl2 + hd + 1usize] = l2;
        split_buf[sl3 + hd] = m3;
        split_buf[sl3 + hd + 1usize] = l3;
    }
}

/// Zero-barrier Wave32 Sparse FlashAttention (`head_dim == 256`, `8` elements/lane).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sparse_flash_attention_plane256_w32_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    selected_pos: &[u32],
    selected_counts: &[u32],
    out: &mut [f32],
    n_heads: u32,
    n_kv_heads: u32,
    n_idx_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    max_selected: u32,
    scale: f32,
    batch: u32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
) {
    let n_planes = (CUBE_DIM_X as usize) / 32usize;
    let pair_idx = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let nh = n_heads as usize;
    let total_pairs = (batch as usize) * nh;
    let valid = pair_idx < total_pairs;

    let b = if valid { pair_idx / nh } else { 0usize };
    let h = if valid { pair_idx % nh } else { 0usize };
    let lane = UNIT_POS_PLANE as usize;
    let hd = head_dim as usize;
    let nkv = n_kv_heads as usize;
    let gqa_group = nh / nkv;
    let kv_h = h / gqa_group;
    let idx_h = if (n_idx_heads as usize) == 1usize {
        0usize
    } else {
        kv_h
    };
    let count_idx = b * (n_idx_heads as usize) + idx_h;
    let count = if valid {
        selected_counts[count_idx] as usize
    } else {
        0usize
    };
    let sel_base = count_idx * (max_selected as usize);

    let d0 = lane * 4usize;
    let d1 = (lane + 32usize) * 4usize;
    let sub0 = d0 / 32usize;
    let in_sub_w0 = (d0 % 32usize) / 4usize;
    let q8_off0 = sub0 * 9usize;
    let sub1 = d1 / 32usize;
    let in_sub_w1 = (d1 % 32usize) / 4usize;
    let q8_off1 = sub1 * 9usize;

    let q_base = (b * nh + h) * hd;
    let q0 = if valid {
        load_sh_vec4(q, q_base + d0)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };
    let q1 = if valid {
        load_sh_vec4(q, q_base + d1)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks && valid {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
    }
    let mut a0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1 = Vector::<f32, Const<4>>::new(0.0f32);

    for s in 0..count {
        let t = selected_pos[sel_base + s] as usize;
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let k0 = read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
        let k1 = read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
        let dot = vec4_dot(q0, k0) + vec4_dot(q1, k1);
        let score = plane_sum(dot) * scale;
        let m_new = f32::max(m_i, score);
        let alpha = Vector::new(f32::exp(m_i - m_new));
        let p = Vector::new(f32::exp(score - m_new));
        let v0 = read_kv_vec4(v_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
        let v1 = read_kv_vec4(v_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
        a0 = fma(p, v0, a0 * alpha);
        a1 = fma(p, v1, a1 * alpha);
        l_i = l_i * f32::exp(m_i - m_new) + f32::exp(score - m_new);
        m_i = m_new;
    }

    if valid {
        let inv_l = Vector::new(select(l_i > 0.0f32, 1.0f32 / l_i, 0.0f32));
        store_sh_vec4(out, q_base + d0, a0 * inv_l);
        store_sh_vec4(out, q_base + d1, a1 * inv_l);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn sparse_flash_attention(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    selected_pos: &GpuBuffer,
    selected_counts: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    n_idx_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    max_selected: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    sparse_flash_attention_with_split(
        dev,
        q,
        block_table,
        k_cache,
        v_cache,
        selected_pos,
        selected_counts,
        out,
        None,
        batch,
        n_heads,
        n_kv_heads,
        n_idx_heads,
        head_dim,
        block_size,
        row_stride_u32,
        max_selected,
        kv_q8,
        cfg,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn sparse_flash_attention_with_split(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    selected_pos: &GpuBuffer,
    selected_counts: &GpuBuffer,
    out: &GpuBuffer,
    split_scratch: Option<&GpuBuffer>,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    n_idx_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    max_selected: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    let has_sinks = cfg.sinks.is_some();
    let sinks_buf = cfg.sinks.unwrap_or(q);
    let words_per_lane = if dev.profile.plane_dim == 32 && head_dim.is_multiple_of(128) {
        head_dim / 128
    } else {
        0
    };
    if (1..=4).contains(&batch)
        && dev.profile.plane_dim == 32
        && max_selected >= 128
        && n_heads.is_multiple_of(4)
        && (n_heads / n_kv_heads.max(1)).is_multiple_of(4)
        && (words_per_lane == 1 || words_per_lane == 2 || words_per_lane == 4)
    {
        let split_kv = 16usize;
        let needed = batch * n_heads * split_kv * (head_dim + 2);
        let owned;
        let split_buf = match split_scratch {
            Some(sb) if sb.len >= needed => sb,
            _ => {
                owned = dev.empty_f32(needed);
                &owned
            }
        };
        unsafe {
            sparse_flash_attention_split_kv_gqa4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static((n_heads / 4) as u32, split_kv as u32, batch as u32),
                CubeDim::new_1d(32),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                selected_pos.as_arg(),
                selected_counts.as_arg(),
                split_buf.as_arg(),
                n_heads as u32,
                n_kv_heads as u32,
                n_idx_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                max_selected as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                words_per_lane as u32,
                split_kv as u32,
            );
            flash_attention_split_reduce_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_heads as u32, batch as u32, 1),
                CubeDim::new_1d(32),
                split_buf.as_arg(),
                out.as_arg(),
                n_heads as u32,
                head_dim as u32,
                words_per_lane as u32,
                split_kv as u32,
            );
        }
        dev.record_launch();
        dev.record_launch();
        return;
    }
    if head_dim == 256 && dev.profile.plane_dim == 32 && dev.max_units_per_cube >= 128 {
        let total_pairs = batch * n_heads;
        let cubes_x = total_pairs.div_ceil(4).max(1) as u32;
        unsafe {
            sparse_flash_attention_plane256_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, 1, 1),
                CubeDim::new_1d(128),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                selected_pos.as_arg(),
                selected_counts.as_arg(),
                out.as_arg(),
                n_heads as u32,
                n_kv_heads as u32,
                n_idx_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                max_selected as u32,
                cfg.scale,
                batch as u32,
                has_sinks,
                kv_q8,
            );
        }
        dev.record_launch();
        return;
    }
    if head_dim == 256 && dev.profile.plane_dim == 64 && dev.max_units_per_cube >= 256 {
        let total_pairs = batch * n_heads;
        let cubes_x = total_pairs.div_ceil(4).max(1) as u32;
        unsafe {
            sparse_flash_attention_plane256_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, 1, 1),
                CubeDim::new_1d(256),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                selected_pos.as_arg(),
                selected_counts.as_arg(),
                out.as_arg(),
                n_heads as u32,
                n_kv_heads as u32,
                n_idx_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                max_selected as u32,
                cfg.scale,
                batch as u32,
                has_sinks,
                kv_q8,
            );
        }
        dev.record_launch();
        return;
    }
    let cube_dim = (head_dim as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        sparse_flash_attention_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            sinks_buf.as_arg(),
            selected_pos.as_arg(),
            selected_counts.as_arg(),
            out.as_arg(),
            n_heads as u32,
            n_kv_heads as u32,
            n_idx_heads as u32,
            head_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            max_selected as u32,
            cfg.scale,
            has_sinks,
            kv_q8,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn relpos_flash_attention(
    dev: &UmaDevice,
    q: &GpuBuffer,
    rel: &GpuBuffer,
    rel_bias: &GpuBuffer,
    sink_logits: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_rel: usize,
    rel_extent: usize,
    block_size: usize,
    row_stride_u32: usize,
    window_size: usize,
    scale: f32,
    kv_q8: bool,
) {
    relpos_flash_attention_with_split(
        dev,
        q,
        rel,
        rel_bias,
        sink_logits,
        block_table,
        k_cache,
        v_cache,
        out,
        None,
        pos_start,
        batch,
        n_heads,
        n_kv_heads,
        head_dim,
        n_rel,
        rel_extent,
        block_size,
        row_stride_u32,
        window_size,
        scale,
        kv_q8,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn relpos_flash_attention_with_split(
    dev: &UmaDevice,
    q: &GpuBuffer,
    rel: &GpuBuffer,
    rel_bias: &GpuBuffer,
    sink_logits: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out: &GpuBuffer,
    split_buf: Option<&GpuBuffer>,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_rel: usize,
    rel_extent: usize,
    block_size: usize,
    row_stride_u32: usize,
    window_size: usize,
    scale: f32,
    kv_q8: bool,
) {
    let rel_bias_rows = (rel_bias.byte_len() / (4 * n_rel.max(1))).min(rel_extent);
    let plane_dim = dev.profile.plane_dim as usize;
    let kv_span = (pos_start + 1).min(if window_size > 0 {
        window_size
    } else {
        usize::MAX
    });
    if batch == 1
        && plane_dim == 32
        && n_heads.is_multiple_of(n_kv_heads)
        && let Some((sb, split_kv)) = choose_split_kv(kv_span, n_heads, head_dim, split_buf)
    {
        if head_dim == 128 || head_dim == 256 || head_dim == 512 {
            let words_per_lane = (head_dim / 128) as u32;
            unsafe {
                relpos_flash_attention_split_kv_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, split_kv, 1),
                    CubeDim::new_1d(32),
                    q.as_arg(),
                    rel.as_arg(),
                    rel_bias.as_arg(),
                    sink_logits.as_arg(),
                    block_table.as_arg(),
                    k_cache.as_arg(),
                    v_cache.as_arg(),
                    sb.as_arg(),
                    pos_start as u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    n_rel as u32,
                    rel_bias_rows as u32,
                    block_size as u32,
                    row_stride_u32 as u32,
                    window_size as u32,
                    scale,
                    kv_q8,
                    words_per_lane,
                    split_kv,
                );
                flash_attention_split_reduce_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, 1, 1),
                    CubeDim::new_1d(32),
                    sb.as_arg(),
                    out.as_arg(),
                    n_heads as u32,
                    head_dim as u32,
                    words_per_lane,
                    split_kv,
                );
            }
            dev.record_launch();
            dev.record_launch();
            return;
        }
        if head_dim == 32 || head_dim == 64 {
            let elems_per_lane = (head_dim / 32) as u32;
            unsafe {
                relpos_flash_attention_split_kv_narrow_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, split_kv, 1),
                    CubeDim::new_1d(32),
                    q.as_arg(),
                    rel.as_arg(),
                    rel_bias.as_arg(),
                    sink_logits.as_arg(),
                    block_table.as_arg(),
                    k_cache.as_arg(),
                    v_cache.as_arg(),
                    sb.as_arg(),
                    pos_start as u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    n_rel as u32,
                    rel_bias_rows as u32,
                    block_size as u32,
                    row_stride_u32 as u32,
                    window_size as u32,
                    scale,
                    kv_q8,
                    elems_per_lane,
                    split_kv,
                );
                flash_attention_split_reduce_narrow_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, 1, 1),
                    CubeDim::new_1d(32),
                    sb.as_arg(),
                    out.as_arg(),
                    head_dim as u32,
                    elems_per_lane,
                    split_kv,
                );
            }
            dev.record_launch();
            dev.record_launch();
            return;
        }
    }
    if plane_dim == 32 && n_heads.is_multiple_of(n_kv_heads) {
        if head_dim == 128 || head_dim == 256 || head_dim == 512 {
            let words_per_lane = (head_dim / 128) as u32;
            unsafe {
                relpos_flash_attention_plane_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(batch as u32, n_heads as u32, 1),
                    CubeDim::new_1d(32),
                    q.as_arg(),
                    rel.as_arg(),
                    rel_bias.as_arg(),
                    sink_logits.as_arg(),
                    block_table.as_arg(),
                    k_cache.as_arg(),
                    v_cache.as_arg(),
                    out.as_arg(),
                    pos_start as u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    n_rel as u32,
                    rel_bias_rows as u32,
                    block_size as u32,
                    row_stride_u32 as u32,
                    window_size as u32,
                    scale,
                    kv_q8,
                    words_per_lane,
                );
            }
            dev.record_launch();
            return;
        }
        if head_dim == 32 || head_dim == 64 {
            let elems_per_lane = (head_dim / 32) as u32;
            unsafe {
                relpos_flash_attention_plane_narrow_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(batch as u32, n_heads as u32, 1),
                    CubeDim::new_1d(32),
                    q.as_arg(),
                    rel.as_arg(),
                    rel_bias.as_arg(),
                    sink_logits.as_arg(),
                    block_table.as_arg(),
                    k_cache.as_arg(),
                    v_cache.as_arg(),
                    out.as_arg(),
                    pos_start as u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    n_rel as u32,
                    rel_bias_rows as u32,
                    block_size as u32,
                    row_stride_u32 as u32,
                    window_size as u32,
                    scale,
                    kv_q8,
                    elems_per_lane,
                );
            }
            dev.record_launch();
            return;
        }
    }
    let cube_dim = (head_dim as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        relpos_flash_attention_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            rel.as_arg(),
            rel_bias.as_arg(),
            sink_logits.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            out.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            n_rel as u32,
            rel_bias_rows as u32,
            block_size as u32,
            row_stride_u32 as u32,
            window_size as u32,
            scale,
            kv_q8,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn csa2_flash_attention(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    comp_kv: &GpuBuffer,
    sel_comp_ids: &GpuBuffer,
    sel_comp_counts: &GpuBuffer,
    out: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    max_sel_comp: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    csa2_flash_attention_with_split(
        dev,
        q,
        block_table,
        k_cache,
        comp_kv,
        sel_comp_ids,
        sel_comp_counts,
        out,
        None,
        pos_start,
        batch,
        n_heads,
        head_dim,
        block_size,
        row_stride_u32,
        max_sel_comp,
        kv_q8,
        cfg,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn csa2_flash_attention_with_split(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    comp_kv: &GpuBuffer,
    sel_comp_ids: &GpuBuffer,
    sel_comp_counts: &GpuBuffer,
    out: &GpuBuffer,
    split_buf: Option<&GpuBuffer>,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    max_sel_comp: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    if batch == 0 || n_heads == 0 {
        return;
    }
    let has_sinks = cfg.sinks.is_some();
    let sinks_buf = cfg.sinks.unwrap_or(q);
    if dev.profile.plane_dim == 32 && (head_dim == 128 || head_dim == 256 || head_dim == 512) {
        let words_per_lane = (head_dim / 128) as u32;
        let kv_visible = if cfg.window_size > 0 {
            (pos_start + 1).min(cfg.window_size)
        } else {
            pos_start + 1
        };
        let est_len = kv_visible + max_sel_comp;
        let split_kv = if batch == 1 {
            if let Some(sb) = split_buf {
                let max_splits_buf = sb.len / (n_heads * (head_dim + 2)).max(1);
                let mut picked = 1u32;
                for cand in [32u32, 16, 8, 4, 2] {
                    if (cand as usize) <= max_splits_buf && est_len >= (cand as usize) * 32 {
                        picked = cand;
                        break;
                    }
                }
                picked
            } else {
                1u32
            }
        } else {
            1u32
        };

        if split_kv > 1 {
            let sb = split_buf.unwrap();
            if head_dim == 512 && n_heads.is_multiple_of(2) && batch == 1 {
                unsafe {
                    csa2_flash_attention_512_split_kv_gqa2_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static((n_heads / 2) as u32, split_kv, 1),
                        CubeDim::new_1d(32),
                        q.as_arg(),
                        block_table.as_arg(),
                        k_cache.as_arg(),
                        comp_kv.as_arg(),
                        sel_comp_ids.as_arg(),
                        sel_comp_counts.as_arg(),
                        sinks_buf.as_arg(),
                        out.as_arg(),
                        sb.as_arg(),
                        pos_start as u32,
                        n_heads as u32,
                        block_size as u32,
                        row_stride_u32 as u32,
                        cfg.window_size as u32,
                        max_sel_comp as u32,
                        cfg.scale,
                        has_sinks,
                        kv_q8,
                        split_kv,
                        false,
                        true,
                    );
                    flash_attention_split_reduce_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static(n_heads as u32, 1, 1),
                        CubeDim::new_1d(32),
                        sb.as_arg(),
                        out.as_arg(),
                        n_heads as u32,
                        head_dim as u32,
                        words_per_lane,
                        split_kv,
                    );
                }
                dev.record_launch();
                dev.record_launch();
                return;
            }
            unsafe {
                csa2_flash_attention_split_kv_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, split_kv, 1),
                    CubeDim::new_1d(32),
                    q.as_arg(),
                    block_table.as_arg(),
                    k_cache.as_arg(),
                    comp_kv.as_arg(),
                    sel_comp_ids.as_arg(),
                    sel_comp_counts.as_arg(),
                    sinks_buf.as_arg(),
                    out.as_arg(),
                    sb.as_arg(),
                    pos_start as u32,
                    n_heads as u32,
                    head_dim as u32,
                    block_size as u32,
                    row_stride_u32 as u32,
                    cfg.window_size as u32,
                    max_sel_comp as u32,
                    cfg.scale,
                    words_per_lane,
                    has_sinks,
                    kv_q8,
                    split_kv,
                    false,
                );
                flash_attention_split_reduce_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, 1, 1),
                    CubeDim::new_1d(32),
                    sb.as_arg(),
                    out.as_arg(),
                    n_heads as u32,
                    head_dim as u32,
                    words_per_lane,
                    split_kv,
                );
            }
            dev.record_launch();
            dev.record_launch();
            return;
        }

        if head_dim == 512 && n_heads.is_multiple_of(2) && batch == 1 && est_len >= 512 {
            unsafe {
                csa2_flash_attention_512_split_kv_gqa2_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static((n_heads / 2) as u32, 1, 1),
                    CubeDim::new_1d(32),
                    q.as_arg(),
                    block_table.as_arg(),
                    k_cache.as_arg(),
                    comp_kv.as_arg(),
                    sel_comp_ids.as_arg(),
                    sel_comp_counts.as_arg(),
                    sinks_buf.as_arg(),
                    out.as_arg(),
                    out.as_arg(),
                    pos_start as u32,
                    n_heads as u32,
                    block_size as u32,
                    row_stride_u32 as u32,
                    cfg.window_size as u32,
                    max_sel_comp as u32,
                    cfg.scale,
                    has_sinks,
                    kv_q8,
                    1u32,
                    true,
                    true,
                );
            }
            dev.record_launch();
            return;
        }

        unsafe {
            csa2_flash_attention_split_kv_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_heads as u32, 1, batch as u32),
                CubeDim::new_1d(32),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                comp_kv.as_arg(),
                sel_comp_ids.as_arg(),
                sel_comp_counts.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                out.as_arg(),
                pos_start as u32,
                n_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                cfg.window_size as u32,
                max_sel_comp as u32,
                cfg.scale,
                words_per_lane,
                has_sinks,
                kv_q8,
                1u32,
                true,
            );
        }
        dev.record_launch();
        return;
    }

    let cube_dim = (head_dim as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        csa2_flash_attention_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            comp_kv.as_arg(),
            sel_comp_ids.as_arg(),
            sel_comp_counts.as_arg(),
            sinks_buf.as_arg(),
            out.as_arg(),
            pos_start as u32,
            n_heads as u32,
            head_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            cfg.window_size as u32,
            max_sel_comp as u32,
            cfg.scale,
            has_sinks,
            kv_q8,
        );
    }
    dev.record_launch();
}

/// Tied `K == V` 2-head GQA Split-KV FlashAttention for full-window `head_dim = 512`, `n_kv_heads = 1`
/// decode layers (`batch == 1`, Wave32). Reads each paged KV row once per 2 query heads with zero
/// duplicate V loads and zero register spills on RDNA 3.5.
#[allow(clippy::too_many_arguments)]
pub fn tied_flash_attention_512_with_split(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    out: &GpuBuffer,
    split_buf: Option<&GpuBuffer>,
    pos_start: usize,
    n_heads: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    if n_heads == 0 {
        return;
    }
    let has_sinks = cfg.sinks.is_some();
    let sinks_buf = cfg.sinks.unwrap_or(q);
    let head_dim = 512usize;
    let words_per_lane = 4u32;
    let kv_visible = if cfg.window_size > 0 {
        (pos_start + 1).min(cfg.window_size)
    } else {
        pos_start + 1
    };
    let split_kv = if let Some(sb) = split_buf {
        let max_splits_buf = sb.len / (n_heads * (head_dim + 2)).max(1);
        let mut picked = 1u32;
        for cand in [32u32, 16, 8, 4, 2] {
            if (cand as usize) <= max_splits_buf && kv_visible >= (cand as usize) * 32 {
                picked = cand;
                break;
            }
        }
        picked
    } else {
        1u32
    };
    if split_kv > 1 {
        let sb = split_buf.unwrap();
        unsafe {
            csa2_flash_attention_512_split_kv_gqa2_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static((n_heads / 2) as u32, split_kv, 1),
                CubeDim::new_1d(32),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                q.as_arg(),
                block_table.as_arg(),
                block_table.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                sb.as_arg(),
                pos_start as u32,
                n_heads as u32,
                block_size as u32,
                row_stride_u32 as u32,
                cfg.window_size as u32,
                0u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                split_kv,
                false,
                false,
            );
            flash_attention_split_reduce_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_heads as u32, 1, 1),
                CubeDim::new_1d(32),
                sb.as_arg(),
                out.as_arg(),
                n_heads as u32,
                head_dim as u32,
                words_per_lane,
                split_kv,
            );
        }
        dev.record_launch();
        dev.record_launch();
    } else {
        unsafe {
            csa2_flash_attention_512_split_kv_gqa2_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static((n_heads / 2) as u32, 1, 1),
                CubeDim::new_1d(32),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                q.as_arg(),
                block_table.as_arg(),
                block_table.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                out.as_arg(),
                pos_start as u32,
                n_heads as u32,
                block_size as u32,
                row_stride_u32 as u32,
                cfg.window_size as u32,
                0u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                1u32,
                true,
                false,
            );
        }
        dev.record_launch();
    }
}
