use super::super::decode::*;
use super::super::*;
use crate::kernels::backend::{Device, GpuBuffer};

/// Inkling 2 NoPE Relative-Position Bias Attention + Per-Query Learned Sink:
/// `score(pos_q, pos_k) = dot(Q, K) * scale + rel_logit(dist) - sink_logit[b, h]`
/// where `rel_bias` has shape `[rel_extent - 1, n_rel]` (or row `d = pos_q - pos_k`, `0` if `d >= rel_extent - 1`),
/// and softmax denominator includes a zero-sink `exp(0 - m)`.
#[cube(launch_unchecked)]
pub(crate) fn relpos_flash_attention_kernel(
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
pub(crate) fn relpos_flash_attention_split_kv_kernel(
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
pub(crate) fn relpos_flash_attention_split_kv_narrow_kernel(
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
        f32::new(0.0)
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
pub(crate) fn relpos_flash_attention_plane_kernel(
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
pub(crate) fn relpos_flash_attention_plane_narrow_kernel(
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
        f32::new(0.0)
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
#[allow(clippy::too_many_arguments)]
pub fn relpos_flash_attention(
    dev: &Device,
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
    dev: &Device,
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
