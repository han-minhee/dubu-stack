use super::super::decode::*;
use super::super::*;
use crate::backend::{Device, GpuBuffer};

/// Sparse Paged FlashAttention (shared by Qwen 4 QSA, DeepSeek V4.1 CSA2, and MiniMax M3.1 MSA).
///
/// `selected_pos` has layout `[batch, n_kv_heads_idx, max_selected]` (where `n_kv_heads_idx == 1`
/// when shared across all heads like QSA/CSA2, or `n_kv_heads` for per-GQA-head MSA).
/// `selected_counts` has layout `[batch * n_kv_heads_idx]`.
#[cube(launch_unchecked)]
pub(crate) fn sparse_flash_attention_kernel(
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
/// Barrier-free wave-64 sparse FlashAttention (`head_dim = 256`, 4 planes per WG, 4 dims/lane).
/// Avoids shared memory and workgroup barriers by reducing QK dot products with `plane_sum`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(crate) fn sparse_flash_attention_plane256_kernel(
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
pub(crate) fn sparse_flash_attention_split_kv_gqa4_kernel(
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
pub(crate) fn sparse_flash_attention_plane256_w32_kernel(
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
    dev: &Device,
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
    dev: &Device,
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
