use super::super::decode::*;
use super::super::*;
use crate::backend::{Device, GpuBuffer};

/// DeepSeek V4.1 CSA2 attention combining local sliding-window raw KV cache (paged F16/Q8_0,
/// where `K == V` tied latent) and selected compressed F32 KV latent rows `[n_comp, kv_dim]`.
#[cube(launch_unchecked)]
pub(crate) fn csa2_flash_attention_kernel(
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
pub(crate) fn csa2_flash_attention_split_kv_kernel(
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
pub(crate) fn csa2_flash_attention_512_split_kv_gqa2_kernel(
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
#[allow(clippy::too_many_arguments)]
pub fn csa2_flash_attention(
    dev: &Device,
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
    dev: &Device,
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
    dev: &Device,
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
