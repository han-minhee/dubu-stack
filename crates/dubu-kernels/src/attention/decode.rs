#[allow(unused_imports)]
use super::mla::*;
#[allow(unused_imports)]
use super::prefill::*;
#[allow(unused_imports)]
use super::sparse_csa2_relpos::*;

use crate::backend::{GpuBuffer, UmaDevice};

#[allow(unused_imports)]
use super::*;

/// Extended GQA Online-Softmax FlashAttention (`F16` / `Q8_0`, SWA, custom scale, attention sinks, `head_dim <= 512`).
#[cube(launch_unchecked)]
pub(super) fn flash_attention_ex_kernel(
    q: &[f32],
    block_table: &[u32],
    seq_lens: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    bt_stride: u32,
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] batched_seqs: bool,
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
    let kv_len = if batched_seqs {
        seq_lens[b] as usize
    } else {
        (pos_start as usize) + b + 1usize
    };
    let bt_base = if batched_seqs {
        b * (bt_stride as usize)
    } else {
        usize::new(0i64)
    };
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };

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

    for t in t_start..kv_len {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[bt_base + blk_idx] as usize;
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
        out[q_base + tid] = acc0 / l_i;
    }
    if d1 < hd {
        out[q_base + d1] = acc1 / l_i;
    }
}

/// Zero-barrier single-plane online-softmax FlashAttention supporting any `batch >= 1` (`words_per_lane` in `{1, 2}`):
/// Each lane owns 4 contiguous elements per word (aligned within `Q8_0` 32-elem sub-blocks),
/// holding `q` and `acc` in registers and reducing `dot` with a single subgroup `plane_sum`.
#[cube(launch_unchecked)]
pub(super) fn flash_attention_plane_kernel(
    q: &[f32],
    block_table: &[u32],
    seq_lens: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    bt_stride: u32,
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] words_per_lane: u32,
    #[comptime] batched_seqs: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let gqa_group = nh / nkv;
    let kv_h = h / gqa_group;
    let kv_len = if batched_seqs {
        seq_lens[b] as usize
    } else {
        (pos_start as usize) + b + 1usize
    };
    let bt_base = if batched_seqs {
        b * (bt_stride as usize)
    } else {
        usize::new(0i64)
    };
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };

    let q_base = (b * nh + h) * hd;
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

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
    }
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
        let phys_blk = block_table[bt_base + blk_idx] as usize;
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

        let score = plane_sum(local_dot) * scale;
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

/// Zero-barrier single-plane online-softmax FlashAttention for `batch == 1` emitting `Q8_1` directly.
#[cube(launch_unchecked)]
pub(super) fn flash_attention_plane_q8_1_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    out_qs: &mut [u32],
    out_scales: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] words_per_lane: u32,
) {
    let h = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let kv_len = (pos_start as usize) + 1usize;
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };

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

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
    }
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

        let score = plane_sum(local_dot) * scale;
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
    write_q8_1_vec4(out_qs, out_scales, q_base + d0, lane, acc0 * inv_l);
    if words_per_lane >= 2u32 {
        write_q8_1_vec4(out_qs, out_scales, q_base + d1, lane, acc1 * inv_l);
    }
    if words_per_lane == 4u32 {
        write_q8_1_vec4(out_qs, out_scales, q_base + d2, lane, acc2 * inv_l);
        write_q8_1_vec4(out_qs, out_scales, q_base + d3, lane, acc3 * inv_l);
    }
}

/// Pass 1 of Split-KV FlashDecoding (`batch == 1`): computes partial `(acc, m_s, l_s)` per KV slice.
#[cube(launch_unchecked)]
pub(super) fn flash_attention_split_kv_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    split_buf: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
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
    let kv_len = (pos_start as usize) + 1usize;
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

            let score = plane_sum(local_dot) * scale;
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

/// Pass 2 of Split-KV FlashDecoding: merges the `split_kv` partial split states with exact log-sum-exp rescaling.
#[cube(launch_unchecked)]
pub(super) fn flash_attention_split_reduce_kernel(
    split_buf: &[f32],
    out: &mut [f32],
    n_heads: u32,
    head_dim: u32,
    #[comptime] words_per_lane: u32,
    #[comptime] split_kv: u32,
) {
    let split_kv_u = comptime!(split_kv as usize);
    let h = CUBE_POS_X as usize;
    let b = CUBE_POS_Y as usize;
    let bh = b * (n_heads as usize) + h;
    let lane = UNIT_POS_X as usize;
    let hd = head_dim as usize;
    let split_stride = hd + 2usize;
    let pd = CUBE_DIM_X as usize;
    let d0 = lane * 4usize;
    let d1 = (lane + pd) * 4usize;
    let d2 = (lane + pd * 2usize) * 4usize;
    let d3 = (lane + pd * 3usize) * 4usize;

    let mut m_global = f32::new(-1.0e30_f32);
    #[unroll]
    for s in 0..split_kv_u {
        let slot_base = (bh * split_kv_u + s) * split_stride;
        let ls = split_buf[slot_base + hd + 1usize];
        let ms = split_buf[slot_base + hd];
        m_global = select(ls > 0.0f32, f32::max(m_global, ms), m_global);
    }

    let mut l_global = 0.0f32;
    let mut o0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut o1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut o2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut o3 = Vector::<f32, Const<4>>::new(0.0f32);
    #[unroll]
    for s in 0..split_kv_u {
        let slot_base = (bh * split_kv_u + s) * split_stride;
        let ls = split_buf[slot_base + hd + 1usize];
        let ms = split_buf[slot_base + hd];
        let w_s = select(ls > 0.0f32, f32::exp(ms - m_global), 0.0f32);
        l_global += w_s * ls;
        let vw = Vector::new(w_s);
        let mut a0 = Vector::<f32, Const<4>>::empty();
        a0.insert(0usize, split_buf[slot_base + d0]);
        a0.insert(1usize, split_buf[slot_base + d0 + 1usize]);
        a0.insert(2usize, split_buf[slot_base + d0 + 2usize]);
        a0.insert(3usize, split_buf[slot_base + d0 + 3usize]);
        o0 = fma(vw, a0, o0);
        if words_per_lane >= 2u32 {
            let mut a1 = Vector::<f32, Const<4>>::empty();
            a1.insert(0usize, split_buf[slot_base + d1]);
            a1.insert(1usize, split_buf[slot_base + d1 + 1usize]);
            a1.insert(2usize, split_buf[slot_base + d1 + 2usize]);
            a1.insert(3usize, split_buf[slot_base + d1 + 3usize]);
            o1 = fma(vw, a1, o1);
        }
        if words_per_lane == 4u32 {
            let mut a2 = Vector::<f32, Const<4>>::empty();
            a2.insert(0usize, split_buf[slot_base + d2]);
            a2.insert(1usize, split_buf[slot_base + d2 + 1usize]);
            a2.insert(2usize, split_buf[slot_base + d2 + 2usize]);
            a2.insert(3usize, split_buf[slot_base + d2 + 3usize]);
            o2 = fma(vw, a2, o2);
            let mut a3 = Vector::<f32, Const<4>>::empty();
            a3.insert(0usize, split_buf[slot_base + d3]);
            a3.insert(1usize, split_buf[slot_base + d3 + 1usize]);
            a3.insert(2usize, split_buf[slot_base + d3 + 2usize]);
            a3.insert(3usize, split_buf[slot_base + d3 + 3usize]);
            o3 = fma(vw, a3, o3);
        }
    }

    let inv_l = Vector::new(select(l_global > 0.0f32, 1.0f32 / l_global, 0.0f32));
    let r0 = o0 * inv_l;
    let out_base = bh * hd;
    out[out_base + d0] = r0.extract(0usize);
    out[out_base + d0 + 1usize] = r0.extract(1usize);
    out[out_base + d0 + 2usize] = r0.extract(2usize);
    out[out_base + d0 + 3usize] = r0.extract(3usize);
    if words_per_lane >= 2u32 {
        let r1 = o1 * inv_l;
        out[out_base + d1] = r1.extract(0usize);
        out[out_base + d1 + 1usize] = r1.extract(1usize);
        out[out_base + d1 + 2usize] = r1.extract(2usize);
        out[out_base + d1 + 3usize] = r1.extract(3usize);
    }
    if words_per_lane == 4u32 {
        let r2 = o2 * inv_l;
        let r3 = o3 * inv_l;
        out[out_base + d2] = r2.extract(0usize);
        out[out_base + d2 + 1usize] = r2.extract(1usize);
        out[out_base + d2 + 2usize] = r2.extract(2usize);
        out[out_base + d2 + 3usize] = r2.extract(3usize);
        out[out_base + d3] = r3.extract(0usize);
        out[out_base + d3 + 1usize] = r3.extract(1usize);
        out[out_base + d3 + 2usize] = r3.extract(2usize);
        out[out_base + d3 + 3usize] = r3.extract(3usize);
    }
}

/// 4-head GQA Split-KV Flash-Decoding (`words_per_lane <= 4`, i.e., `head_dim <= 512` on Wave32):
/// loads K and V once per KV row and shares them across 4 query heads (4x DRAM KV BW reduction).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
pub(super) fn flash_attention_split_kv_gqa4_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    split_buf: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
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
    let lane = UNIT_POS_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h0 / (nh / nkv);
    let kv_len = (pos_start as usize) + 1usize;
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };
    let total_len = kv_len - t_start;
    let chunk = total_len.div_ceil(n_splits);
    let s_start = t_start + split_id * chunk;
    let s_end_raw = s_start + chunk;
    let s_end = select(s_end_raw < kv_len, s_end_raw, kv_len);

    let pd = CUBE_DIM_X as usize;
    let d0 = lane * 4usize;
    let d1 = (lane + pd) * 4usize;
    let d2 = (lane + pd * 2usize) * 4usize;
    let d3 = (lane + pd * 3usize) * 4usize;

    let q_b0 = h0 * hd;
    let q_b1 = h1 * hd;
    let q_b2 = h2 * hd;
    let q_b3 = h3 * hd;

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
        for t in s_start..s_end {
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
    let sl0 = (h0 * n_splits + split_id) * split_stride;
    let sl1 = (h1 * n_splits + split_id) * split_stride;
    let sl2 = (h2 * n_splits + split_id) * split_stride;
    let sl3 = (h3 * n_splits + split_id) * split_stride;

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

/// Pass 1 of Split-KV FlashDecoding (`batch == 1`) pairing 2 GQA heads sharing one `kv_h`.
#[cube(launch_unchecked)]
pub(super) fn flash_attention_split_kv_pair_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    split_buf: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] words_per_lane: u32,
    #[comptime] split_kv: u32,
) {
    let split_kv_u = comptime!(split_kv as usize);
    let h0 = (CUBE_POS_X as usize) * 2usize;
    let h1 = h0 + 1usize;
    let split_id = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h0 / (nh / nkv);
    let kv_len = (pos_start as usize) + 1usize;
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

    let qa_base = h0 * hd;
    let qb_base = h1 * hd;
    let pd = CUBE_DIM_X as usize;
    let d0 = lane * 4usize;
    let mut qva0 = Vector::<f32, Const<4>>::empty();
    qva0.insert(0usize, q[qa_base + d0]);
    qva0.insert(1usize, q[qa_base + d0 + 1usize]);
    qva0.insert(2usize, q[qa_base + d0 + 2usize]);
    qva0.insert(3usize, q[qa_base + d0 + 3usize]);
    let mut qvb0 = Vector::<f32, Const<4>>::empty();
    qvb0.insert(0usize, q[qb_base + d0]);
    qvb0.insert(1usize, q[qb_base + d0 + 1usize]);
    qvb0.insert(2usize, q[qb_base + d0 + 2usize]);
    qvb0.insert(3usize, q[qb_base + d0 + 3usize]);

    let d1 = (lane + pd) * 4usize;
    let d2 = (lane + pd * 2usize) * 4usize;
    let d3 = (lane + pd * 3usize) * 4usize;
    let mut qva1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut qvb1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut qva2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut qvb2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut qva3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut qvb3 = Vector::<f32, Const<4>>::new(0.0f32);
    if words_per_lane >= 2u32 {
        qva1.insert(0usize, q[qa_base + d1]);
        qva1.insert(1usize, q[qa_base + d1 + 1usize]);
        qva1.insert(2usize, q[qa_base + d1 + 2usize]);
        qva1.insert(3usize, q[qa_base + d1 + 3usize]);
        qvb1.insert(0usize, q[qb_base + d1]);
        qvb1.insert(1usize, q[qb_base + d1 + 1usize]);
        qvb1.insert(2usize, q[qb_base + d1 + 2usize]);
        qvb1.insert(3usize, q[qb_base + d1 + 3usize]);
    }
    if words_per_lane == 4u32 {
        qva2.insert(0usize, q[qa_base + d2]);
        qva2.insert(1usize, q[qa_base + d2 + 1usize]);
        qva2.insert(2usize, q[qa_base + d2 + 2usize]);
        qva2.insert(3usize, q[qa_base + d2 + 3usize]);
        qvb2.insert(0usize, q[qb_base + d2]);
        qvb2.insert(1usize, q[qb_base + d2 + 1usize]);
        qvb2.insert(2usize, q[qb_base + d2 + 2usize]);
        qvb2.insert(3usize, q[qb_base + d2 + 3usize]);
        qva3.insert(0usize, q[qa_base + d3]);
        qva3.insert(1usize, q[qa_base + d3 + 1usize]);
        qva3.insert(2usize, q[qa_base + d3 + 2usize]);
        qva3.insert(3usize, q[qa_base + d3 + 3usize]);
        qvb3.insert(0usize, q[qb_base + d3]);
        qvb3.insert(1usize, q[qb_base + d3 + 1usize]);
        qvb3.insert(2usize, q[qb_base + d3 + 2usize]);
        qvb3.insert(3usize, q[qb_base + d3 + 3usize]);
    }

    let mut ma = f32::new(-1.0e30_f32);
    let mut la = f32::new(0.0f32);
    let mut mb = f32::new(-1.0e30_f32);
    let mut lb = f32::new(0.0f32);
    if has_sinks && split_id == 0usize {
        ma = sinks[h0];
        la = f32::new(1.0f32);
        mb = sinks[h1];
        lb = f32::new(1.0f32);
    }
    let mut acca0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acca1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acca2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acca3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut accb0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut accb1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut accb2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut accb3 = Vector::<f32, Const<4>>::new(0.0f32);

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

            let k0 = read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
            let kda0 = qva0 * k0;
            let kdb0 = qvb0 * k0;
            let mut dot_a = kda0.extract(0usize)
                + kda0.extract(1usize)
                + kda0.extract(2usize)
                + kda0.extract(3usize);
            let mut dot_b = kdb0.extract(0usize)
                + kdb0.extract(1usize)
                + kdb0.extract(2usize)
                + kdb0.extract(3usize);
            if words_per_lane >= 2u32 {
                let k1 = read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
                let kda1 = qva1 * k1;
                let kdb1 = qvb1 * k1;
                dot_a += kda1.extract(0usize)
                    + kda1.extract(1usize)
                    + kda1.extract(2usize)
                    + kda1.extract(3usize);
                dot_b += kdb1.extract(0usize)
                    + kdb1.extract(1usize)
                    + kdb1.extract(2usize)
                    + kdb1.extract(3usize);
            }
            if words_per_lane == 4u32 {
                let k2 = read_kv_vec4(k_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8);
                let k3 = read_kv_vec4(k_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8);
                let kda2 = qva2 * k2;
                let kda3 = qva3 * k3;
                let kdb2 = qvb2 * k2;
                let kdb3 = qvb3 * k3;
                dot_a += kda2.extract(0usize)
                    + kda2.extract(1usize)
                    + kda2.extract(2usize)
                    + kda2.extract(3usize)
                    + kda3.extract(0usize)
                    + kda3.extract(1usize)
                    + kda3.extract(2usize)
                    + kda3.extract(3usize);
                dot_b += kdb2.extract(0usize)
                    + kdb2.extract(1usize)
                    + kdb2.extract(2usize)
                    + kdb2.extract(3usize)
                    + kdb3.extract(0usize)
                    + kdb3.extract(1usize)
                    + kdb3.extract(2usize)
                    + kdb3.extract(3usize);
            }

            let score_a = plane_sum(dot_a) * scale;
            let score_b = plane_sum(dot_b) * scale;

            let ma_new = f32::max(ma, score_a);
            let alpha_a = f32::exp(ma - ma_new);
            let p_a = f32::exp(score_a - ma_new);
            let vaa = Vector::new(alpha_a);
            let vpa = Vector::new(p_a);

            let mb_new = f32::max(mb, score_b);
            let alpha_b = f32::exp(mb - mb_new);
            let p_b = f32::exp(score_b - mb_new);
            let vab = Vector::new(alpha_b);
            let vpb = Vector::new(p_b);

            let v0 = read_kv_vec4(v_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
            acca0 = fma(vpa, v0, acca0 * vaa);
            accb0 = fma(vpb, v0, accb0 * vab);
            if words_per_lane >= 2u32 {
                let v1 = read_kv_vec4(v_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
                acca1 = fma(vpa, v1, acca1 * vaa);
                accb1 = fma(vpb, v1, accb1 * vab);
            }
            if words_per_lane == 4u32 {
                let v2 = read_kv_vec4(v_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8);
                let v3 = read_kv_vec4(v_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8);
                acca2 = fma(vpa, v2, acca2 * vaa);
                accb2 = fma(vpb, v2, accb2 * vab);
                acca3 = fma(vpa, v3, acca3 * vaa);
                accb3 = fma(vpb, v3, accb3 * vab);
            }
            la = la * alpha_a + p_a;
            ma = ma_new;
            lb = lb * alpha_b + p_b;
            mb = mb_new;
        }
    }

    let split_stride = hd + 2usize;
    let slot_a = (h0 * split_kv_u + split_id) * split_stride;
    split_buf[slot_a + d0] = acca0.extract(0usize);
    split_buf[slot_a + d0 + 1usize] = acca0.extract(1usize);
    split_buf[slot_a + d0 + 2usize] = acca0.extract(2usize);
    split_buf[slot_a + d0 + 3usize] = acca0.extract(3usize);
    let slot_b = (h1 * split_kv_u + split_id) * split_stride;
    split_buf[slot_b + d0] = accb0.extract(0usize);
    split_buf[slot_b + d0 + 1usize] = accb0.extract(1usize);
    split_buf[slot_b + d0 + 2usize] = accb0.extract(2usize);
    split_buf[slot_b + d0 + 3usize] = accb0.extract(3usize);
    if words_per_lane >= 2u32 {
        split_buf[slot_a + d1] = acca1.extract(0usize);
        split_buf[slot_a + d1 + 1usize] = acca1.extract(1usize);
        split_buf[slot_a + d1 + 2usize] = acca1.extract(2usize);
        split_buf[slot_a + d1 + 3usize] = acca1.extract(3usize);
        split_buf[slot_b + d1] = accb1.extract(0usize);
        split_buf[slot_b + d1 + 1usize] = accb1.extract(1usize);
        split_buf[slot_b + d1 + 2usize] = accb1.extract(2usize);
        split_buf[slot_b + d1 + 3usize] = accb1.extract(3usize);
    }
    if words_per_lane == 4u32 {
        split_buf[slot_a + d2] = acca2.extract(0usize);
        split_buf[slot_a + d2 + 1usize] = acca2.extract(1usize);
        split_buf[slot_a + d2 + 2usize] = acca2.extract(2usize);
        split_buf[slot_a + d2 + 3usize] = acca2.extract(3usize);
        split_buf[slot_b + d2] = accb2.extract(0usize);
        split_buf[slot_b + d2 + 1usize] = accb2.extract(1usize);
        split_buf[slot_b + d2 + 2usize] = accb2.extract(2usize);
        split_buf[slot_b + d2 + 3usize] = accb2.extract(3usize);
        split_buf[slot_a + d3] = acca3.extract(0usize);
        split_buf[slot_a + d3 + 1usize] = acca3.extract(1usize);
        split_buf[slot_a + d3 + 2usize] = acca3.extract(2usize);
        split_buf[slot_a + d3 + 3usize] = acca3.extract(3usize);
        split_buf[slot_b + d3] = accb3.extract(0usize);
        split_buf[slot_b + d3 + 1usize] = accb3.extract(1usize);
        split_buf[slot_b + d3 + 2usize] = accb3.extract(2usize);
        split_buf[slot_b + d3 + 3usize] = accb3.extract(3usize);
    }
    if lane == 0usize {
        split_buf[slot_a + hd] = ma;
        split_buf[slot_a + hd + 1usize] = la;
        split_buf[slot_b + hd] = mb;
        split_buf[slot_b + hd + 1usize] = lb;
    }
}

/// Pass 2 of Split-KV FlashDecoding emitting quantized `Q8_1` directly into `(out_qs, out_scales)`.
#[cube(launch_unchecked)]
pub(super) fn flash_attention_split_reduce_q8_1_kernel(
    split_buf: &[f32],
    out_qs: &mut [u32],
    out_scales: &mut [f32],
    head_dim: u32,
    #[comptime] words_per_lane: u32,
    #[comptime] split_kv: u32,
) {
    let split_kv_u = comptime!(split_kv as usize);
    let h = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let hd = head_dim as usize;
    let split_stride = hd + 2usize;
    let pd = CUBE_DIM_X as usize;
    let d0 = lane * 4usize;
    let d1 = (lane + pd) * 4usize;
    let d2 = (lane + pd * 2usize) * 4usize;
    let d3 = (lane + pd * 3usize) * 4usize;

    let mut m_global = f32::new(-1.0e30_f32);
    #[unroll]
    for s in 0..split_kv_u {
        let slot_base = (h * split_kv_u + s) * split_stride;
        let ls = split_buf[slot_base + hd + 1usize];
        let ms = split_buf[slot_base + hd];
        m_global = select(ls > 0.0f32, f32::max(m_global, ms), m_global);
    }

    let mut l_global = 0.0f32;
    let mut o0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut o1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut o2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut o3 = Vector::<f32, Const<4>>::new(0.0f32);
    #[unroll]
    for s in 0..split_kv_u {
        let slot_base = (h * split_kv_u + s) * split_stride;
        let ls = split_buf[slot_base + hd + 1usize];
        let ms = split_buf[slot_base + hd];
        let w_s = select(ls > 0.0f32, f32::exp(ms - m_global), 0.0f32);
        l_global += w_s * ls;
        let vw = Vector::new(w_s);
        let mut a0 = Vector::<f32, Const<4>>::empty();
        a0.insert(0usize, split_buf[slot_base + d0]);
        a0.insert(1usize, split_buf[slot_base + d0 + 1usize]);
        a0.insert(2usize, split_buf[slot_base + d0 + 2usize]);
        a0.insert(3usize, split_buf[slot_base + d0 + 3usize]);
        o0 = fma(vw, a0, o0);
        if words_per_lane >= 2u32 {
            let mut a1 = Vector::<f32, Const<4>>::empty();
            a1.insert(0usize, split_buf[slot_base + d1]);
            a1.insert(1usize, split_buf[slot_base + d1 + 1usize]);
            a1.insert(2usize, split_buf[slot_base + d1 + 2usize]);
            a1.insert(3usize, split_buf[slot_base + d1 + 3usize]);
            o1 = fma(vw, a1, o1);
        }
        if words_per_lane == 4u32 {
            let mut a2 = Vector::<f32, Const<4>>::empty();
            a2.insert(0usize, split_buf[slot_base + d2]);
            a2.insert(1usize, split_buf[slot_base + d2 + 1usize]);
            a2.insert(2usize, split_buf[slot_base + d2 + 2usize]);
            a2.insert(3usize, split_buf[slot_base + d2 + 3usize]);
            o2 = fma(vw, a2, o2);
            let mut a3 = Vector::<f32, Const<4>>::empty();
            a3.insert(0usize, split_buf[slot_base + d3]);
            a3.insert(1usize, split_buf[slot_base + d3 + 1usize]);
            a3.insert(2usize, split_buf[slot_base + d3 + 2usize]);
            a3.insert(3usize, split_buf[slot_base + d3 + 3usize]);
            o3 = fma(vw, a3, o3);
        }
    }

    let inv_l = Vector::new(select(l_global > 0.0f32, 1.0f32 / l_global, 0.0f32));
    let out_base = h * hd;
    write_q8_1_vec4(out_qs, out_scales, out_base + d0, lane, o0 * inv_l);
    if words_per_lane >= 2u32 {
        write_q8_1_vec4(out_qs, out_scales, out_base + d1, lane, o1 * inv_l);
    }
    if words_per_lane == 4u32 {
        write_q8_1_vec4(out_qs, out_scales, out_base + d2, lane, o2 * inv_l);
        write_q8_1_vec4(out_qs, out_scales, out_base + d3, lane, o3 * inv_l);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn flash_attention_ex(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    flash_attention_ex_with_split(
        dev,
        q,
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
        block_size,
        row_stride_u32,
        kv_q8,
        cfg,
    );
}

/// Zero-barrier single-plane online-softmax FlashAttention for narrow head dims (`head_dim == plane_dim`
/// or `2 * plane_dim`, i.e., `head_dim = 64` or `128` on Wave64, or `64` on Wave32).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn flash_attention_plane_narrow_kernel(
    q: &[f32],
    block_table: &[u32],
    seq_lens: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    max_blocks: u32,
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] elems_per_lane: u32,
    #[comptime] batched: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let kv_len = if batched {
        seq_lens[b] as usize
    } else {
        (pos_start as usize) + b + 1usize
    };
    let bt_base = if batched {
        b * (max_blocks as usize)
    } else {
        usize::new(0i64)
    };
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };

    let q_base = (b * nh + h) * hd;
    let d0 = if elems_per_lane == 2u32 {
        lane * 2usize
    } else {
        lane
    };
    let q0 = q[q_base + d0];
    let q1 = if elems_per_lane == 2u32 {
        q[q_base + d0 + 1usize]
    } else {
        f32::new(0.0f32)
    };

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
    }
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    let sub0 = d0 / 32usize;
    let in_sub_w0 = (d0 % 32usize) / 4usize;
    let q8_off0 = sub0 * 9usize;
    let shift0 = ((d0 % 4usize) * 8usize) as u32;

    let bs = block_size as usize;
    let r_stride = row_stride_u32 as usize;
    let slot_step = nkv * r_stride;
    if t_start < kv_len {
        let first_blk = t_start / bs;
        let last_blk = (kv_len - 1usize) / bs;
        let mut blk_idx = first_blk;
        while blk_idx <= last_blk {
            let phys_blk = block_table[bt_base + blk_idx] as usize;
            let slot_lo = select(blk_idx == first_blk, t_start % bs, 0usize);
            let slot_hi = select(blk_idx == last_blk, ((kv_len - 1usize) % bs) + 1usize, bs);
            let mut row_base = ((phys_blk * bs + slot_lo) * nkv + kv_h) * r_stride;
            for _slot in slot_lo..slot_hi {
                let local_dot = if elems_per_lane == 2u32 {
                    let kp = read_kv_pair(k_cache, row_base, d0, q8_off0, in_sub_w0, shift0, kv_q8);
                    q0 * kp.extract(0usize) + q1 * kp.extract(1usize)
                } else {
                    q0 * read_kv_elem(k_cache, row_base, d0, kv_q8)
                };

                let score = plane_sum(local_dot) * scale;
                let m_new = f32::max(m_i, score);
                let alpha = f32::exp(m_i - m_new);
                let p = f32::exp(score - m_new);

                if elems_per_lane == 2u32 {
                    let vp = read_kv_pair(v_cache, row_base, d0, q8_off0, in_sub_w0, shift0, kv_q8);
                    acc0 = fma(p, vp.extract(0usize), acc0 * alpha);
                    acc1 = fma(p, vp.extract(1usize), acc1 * alpha);
                } else {
                    let vv = read_kv_elem(v_cache, row_base, d0, kv_q8);
                    acc0 = fma(p, vv, acc0 * alpha);
                }

                l_i = l_i * alpha + p;
                m_i = m_new;
                row_base += slot_step;
            }
            blk_idx += 1usize;
        }
    }

    let inv_l = select(l_i > 0.0f32, 1.0f32 / l_i, 0.0f32);
    out[q_base + d0] = acc0 * inv_l;
    if elems_per_lane == 2u32 {
        out[q_base + d0 + 1usize] = acc1 * inv_l;
    }
}

/// Pass 1 of Split-KV FlashDecoding for narrow head dims (`head_dim == plane_dim` or `2 * plane_dim`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn flash_attention_split_kv_narrow_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    split_buf: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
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
    let kv_len = (pos_start as usize) + 1usize;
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
    let d0 = if elems_per_lane == 2u32 {
        lane * 2usize
    } else {
        lane
    };
    let q0 = q[q_base + d0];
    let q1 = if elems_per_lane == 2u32 {
        q[q_base + d0 + 1usize]
    } else {
        f32::new(0.0f32)
    };

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks && split_id == 0usize {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
    }
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    let sub0 = d0 / 32usize;
    let in_sub_w0 = (d0 % 32usize) / 4usize;
    let q8_off0 = sub0 * 9usize;
    let shift0 = ((d0 % 4usize) * 8usize) as u32;

    let bs = block_size as usize;
    let r_stride = row_stride_u32 as usize;
    let slot_step = nkv * r_stride;
    if s_start < s_end {
        let first_blk = s_start / bs;
        let last_blk = (s_end - 1usize) / bs;
        let mut blk_idx = first_blk;
        while blk_idx <= last_blk {
            let phys_blk = block_table[blk_idx] as usize;
            let slot_lo = select(blk_idx == first_blk, s_start % bs, 0usize);
            let slot_hi = select(blk_idx == last_blk, ((s_end - 1usize) % bs) + 1usize, bs);
            let mut row_base = ((phys_blk * bs + slot_lo) * nkv + kv_h) * r_stride;
            for _slot in slot_lo..slot_hi {
                let local_dot = if elems_per_lane == 2u32 {
                    let kp = read_kv_pair(k_cache, row_base, d0, q8_off0, in_sub_w0, shift0, kv_q8);
                    q0 * kp.extract(0usize) + q1 * kp.extract(1usize)
                } else {
                    q0 * read_kv_elem(k_cache, row_base, d0, kv_q8)
                };

                let score = plane_sum(local_dot) * scale;
                let m_new = f32::max(m_i, score);
                let alpha = f32::exp(m_i - m_new);
                let p = f32::exp(score - m_new);

                if elems_per_lane == 2u32 {
                    let vp = read_kv_pair(v_cache, row_base, d0, q8_off0, in_sub_w0, shift0, kv_q8);
                    acc0 = fma(p, vp.extract(0usize), acc0 * alpha);
                    acc1 = fma(p, vp.extract(1usize), acc1 * alpha);
                } else {
                    let vv = read_kv_elem(v_cache, row_base, d0, kv_q8);
                    acc0 = fma(p, vv, acc0 * alpha);
                }
                l_i = l_i * alpha + p;
                m_i = m_new;
                row_base += slot_step;
            }
            blk_idx += 1usize;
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

/// Pass 1 of Split-KV FlashDecoding for Wave64 `head_dim == 128` (`elems_per_lane == 2`)
/// sharing each K/V row fetch across 4 GQA query heads (4x DRAM KV BW reduction).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn flash_attention_split_kv_gqa4_w64_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    split_buf: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] split_kv: u32,
) {
    let split_kv_u = comptime!(split_kv as usize);
    let h0 = (CUBE_POS_X as usize) * 4usize;
    let h1 = h0 + 1usize;
    let h2 = h0 + 2usize;
    let h3 = h0 + 3usize;
    let split_id = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h0 / (nh / nkv);
    let kv_len = (pos_start as usize) + 1usize;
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

    let d0 = lane * 2usize;
    let qb0 = h0 * hd + d0;
    let qb1 = h1 * hd + d0;
    let qb2 = h2 * hd + d0;
    let qb3 = h3 * hd + d0;

    let q0a = q[qb0];
    let q0b = q[qb0 + 1usize];
    let q1a = q[qb1];
    let q1b = q[qb1 + 1usize];
    let q2a = q[qb2];
    let q2b = q[qb2 + 1usize];
    let q3a = q[qb3];
    let q3b = q[qb3 + 1usize];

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

    let mut a0a = 0.0f32;
    let mut a0b = 0.0f32;
    let mut a1a = 0.0f32;
    let mut a1b = 0.0f32;
    let mut a2a = 0.0f32;
    let mut a2b = 0.0f32;
    let mut a3a = 0.0f32;
    let mut a3b = 0.0f32;

    let sub0 = d0 / 32usize;
    let in_sub_w0 = (d0 % 32usize) / 4usize;
    let q8_off0 = sub0 * 9usize;
    let shift0 = ((d0 % 4usize) * 8usize) as u32;

    let bs = block_size as usize;
    let r_stride = row_stride_u32 as usize;
    let slot_step = nkv * r_stride;
    if s_start < s_end {
        let first_blk = s_start / bs;
        let last_blk = (s_end - 1usize) / bs;
        let mut blk_idx = first_blk;
        while blk_idx <= last_blk {
            let phys_blk = block_table[blk_idx] as usize;
            let slot_lo = select(blk_idx == first_blk, s_start % bs, 0usize);
            let slot_hi = select(blk_idx == last_blk, ((s_end - 1usize) % bs) + 1usize, bs);
            let mut row_base = ((phys_blk * bs + slot_lo) * nkv + kv_h) * r_stride;
            for _slot in slot_lo..slot_hi {
                let kp = read_kv_pair(k_cache, row_base, d0, q8_off0, in_sub_w0, shift0, kv_q8);
                let ka = kp.extract(0usize);
                let kb = kp.extract(1usize);

                let sc0 = plane_sum(q0a * ka + q0b * kb) * scale;
                let sc1 = plane_sum(q1a * ka + q1b * kb) * scale;
                let sc2 = plane_sum(q2a * ka + q2b * kb) * scale;
                let sc3 = plane_sum(q3a * ka + q3b * kb) * scale;

                let m0n = f32::max(m0, sc0);
                let al0 = f32::exp(m0 - m0n);
                let p0 = f32::exp(sc0 - m0n);
                let m1n = f32::max(m1, sc1);
                let al1 = f32::exp(m1 - m1n);
                let p1 = f32::exp(sc1 - m1n);
                let m2n = f32::max(m2, sc2);
                let al2 = f32::exp(m2 - m2n);
                let p2 = f32::exp(sc2 - m2n);
                let m3n = f32::max(m3, sc3);
                let al3 = f32::exp(m3 - m3n);
                let p3 = f32::exp(sc3 - m3n);

                let vp = read_kv_pair(v_cache, row_base, d0, q8_off0, in_sub_w0, shift0, kv_q8);
                let va = vp.extract(0usize);
                let vb = vp.extract(1usize);

                a0a = fma(p0, va, a0a * al0);
                a0b = fma(p0, vb, a0b * al0);
                a1a = fma(p1, va, a1a * al1);
                a1b = fma(p1, vb, a1b * al1);
                a2a = fma(p2, va, a2a * al2);
                a2b = fma(p2, vb, a2b * al2);
                a3a = fma(p3, va, a3a * al3);
                a3b = fma(p3, vb, a3b * al3);

                l0 = l0 * al0 + p0;
                m0 = m0n;
                l1 = l1 * al1 + p1;
                m1 = m1n;
                l2 = l2 * al2 + p2;
                m2 = m2n;
                l3 = l3 * al3 + p3;
                m3 = m3n;
                row_base += slot_step;
            }
            blk_idx += 1usize;
        }
    }

    let split_stride = hd + 2usize;
    let sl0 = (h0 * split_kv_u + split_id) * split_stride;
    let sl1 = (h1 * split_kv_u + split_id) * split_stride;
    let sl2 = (h2 * split_kv_u + split_id) * split_stride;
    let sl3 = (h3 * split_kv_u + split_id) * split_stride;
    split_buf[sl0 + d0] = a0a;
    split_buf[sl0 + d0 + 1usize] = a0b;
    split_buf[sl1 + d0] = a1a;
    split_buf[sl1 + d0 + 1usize] = a1b;
    split_buf[sl2 + d0] = a2a;
    split_buf[sl2 + d0 + 1usize] = a2b;
    split_buf[sl3 + d0] = a3a;
    split_buf[sl3 + d0 + 1usize] = a3b;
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

/// Pass 2 of Split-KV FlashDecoding for narrow head dims (`elems_per_lane` in `{1, 2}`).
#[cube(launch_unchecked)]
pub(super) fn flash_attention_split_reduce_narrow_kernel(
    split_buf: &[f32],
    out: &mut [f32],
    head_dim: u32,
    #[comptime] elems_per_lane: u32,
    #[comptime] split_kv: u32,
) {
    let split_kv_u = comptime!(split_kv as usize);
    let h = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let hd = head_dim as usize;
    let split_stride = hd + 2usize;
    let d0 = if elems_per_lane == 2u32 {
        lane * 2usize
    } else {
        lane
    };

    let mut m_global = f32::new(-1.0e30_f32);
    #[unroll]
    for s in 0..split_kv_u {
        let slot_base = (h * split_kv_u + s) * split_stride;
        let ls = split_buf[slot_base + hd + 1usize];
        let ms = split_buf[slot_base + hd];
        m_global = select(ls > 0.0f32, f32::max(m_global, ms), m_global);
    }

    let mut l_global = 0.0f32;
    let mut o0 = 0.0f32;
    let mut o1 = 0.0f32;
    #[unroll]
    for s in 0..split_kv_u {
        let slot_base = (h * split_kv_u + s) * split_stride;
        let ls = split_buf[slot_base + hd + 1usize];
        let ms = split_buf[slot_base + hd];
        let w_s = select(ls > 0.0f32, f32::exp(ms - m_global), 0.0f32);
        l_global += w_s * ls;
        o0 = fma(w_s, split_buf[slot_base + d0], o0);
        if elems_per_lane == 2u32 {
            o1 = fma(w_s, split_buf[slot_base + d0 + 1usize], o1);
        }
    }

    let inv_l = 1.0f32 / l_global;
    let out_base = h * hd;
    out[out_base + d0] = o0 * inv_l;
    if elems_per_lane == 2u32 {
        out[out_base + d0 + 1usize] = o1 * inv_l;
    }
}

pub(super) fn choose_split_kv(
    kv_span: usize,
    n_heads: usize,
    head_dim: usize,
    split_buf: Option<&GpuBuffer>,
) -> Option<(&GpuBuffer, u32)> {
    if kv_span < 64 {
        return None;
    }
    let sb = split_buf?;
    let desired = if kv_span > 4096 {
        32usize
    } else if kv_span >= 1024 {
        16usize
    } else if kv_span > 256 || n_heads <= 8 {
        8usize
    } else {
        4usize
    };
    let row_elems = n_heads * (head_dim + 2);
    for cand in [32usize, 16, 8, 4] {
        if cand <= desired && sb.len >= cand * row_elems {
            return Some((sb, cand as u32));
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_split_kv_pass1(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    sinks_buf: &GpuBuffer,
    sb: &GpuBuffer,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    cfg: AttnConfig<'_>,
    has_sinks: bool,
    kv_q8: bool,
    words_per_lane: u32,
    split_kv: u32,
) {
    if n_heads.is_multiple_of(n_kv_heads)
        && (n_heads / n_kv_heads).is_multiple_of(4)
        && words_per_lane <= 4
    {
        unsafe {
            flash_attention_split_kv_gqa4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static((n_heads / 4) as u32, split_kv, 1),
                CubeDim::new_1d(dev.plane_size_min),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                sb.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                words_per_lane,
                split_kv,
            );
        }
    } else if n_heads.is_multiple_of(n_kv_heads)
        && (n_heads / n_kv_heads).is_multiple_of(2)
        && words_per_lane <= 2
    {
        unsafe {
            flash_attention_split_kv_pair_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static((n_heads / 2) as u32, split_kv, 1),
                CubeDim::new_1d(dev.plane_size_min),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                sb.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                words_per_lane,
                split_kv,
            );
        }
    } else {
        unsafe {
            flash_attention_split_kv_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_heads as u32, split_kv, 1),
                CubeDim::new_1d(dev.plane_size_min),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                sb.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                words_per_lane,
                split_kv,
            );
        }
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn flash_attention_ex_with_split(
    dev: &UmaDevice,
    q: &GpuBuffer,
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
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    let has_sinks = cfg.sinks.is_some();
    let sinks_buf = cfg.sinks.unwrap_or(q);
    let prof_plane_dim = dev.profile.plane_dim as usize;
    if prof_plane_dim == 32
        && dev.supports_cmma_f16_f32
        && dev.profile.max_shared_mem_bytes >= wmma_flash_attn_required_lds(head_dim)
        && batch >= 16
        && (head_dim == 128 || head_dim == 256 || head_dim == 512)
        && n_heads.is_multiple_of(n_kv_heads)
    {
        let x_cubes = batch.div_ceil(16) as u32;
        unsafe {
            flash_attention_prefill_wmma_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(x_cubes, n_heads as u32, 1),
                CubeDim::new_1d(128),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                pos_start as u32,
                batch as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                row_stride_u32 as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                head_dim,
            );
        }
        dev.record_launch();
        return;
    }
    if !dev.supports_cmma_f16_f32
        && dev.supports_cmma8_f16_f32
        && prof_plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 32 * 1024
        && batch >= 16
        && (head_dim == 64 || head_dim == 128 || head_dim == 256)
        && n_heads.is_multiple_of(n_kv_heads)
    {
        let x_cubes = batch.div_ceil(16) as u32;
        unsafe {
            flash_attention_prefill_cmma8_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(x_cubes, n_heads as u32, 1),
                CubeDim::new_1d(128),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                pos_start as u32,
                batch as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                row_stride_u32 as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                head_dim,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 16
        && (head_dim == 64 || head_dim == 128 || head_dim == 256 || head_dim == 512)
        && dev.max_units_per_cube >= 256
        && (256usize).is_multiple_of(prof_plane_dim)
        && head_dim.is_multiple_of(4 * prof_plane_dim)
        && head_dim / (4 * prof_plane_dim) <= 4
    {
        let words_per_lane = (head_dim / (4 * prof_plane_dim)) as u32;
        let n_planes = 256 / prof_plane_dim;
        let q_per_wg = n_planes * 2;
        let x_cubes = batch.div_ceil(q_per_wg) as u32;
        unsafe {
            flash_attention_prefill_tiled_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(x_cubes, n_heads as u32, 1),
                CubeDim::new_1d(256),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                pos_start as u32,
                batch as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                row_stride_u32 as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                head_dim,
                words_per_lane,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 16
        && (head_dim == 64 || head_dim == 128)
        && dev.max_units_per_cube >= 256
        && (256usize).is_multiple_of(prof_plane_dim)
        && head_dim.is_multiple_of(prof_plane_dim)
        && (head_dim / prof_plane_dim) <= 4
    {
        let elems_per_lane = (head_dim / prof_plane_dim) as u32;
        let n_planes = 256 / prof_plane_dim;
        let q_per_wg = n_planes * 2;
        let x_cubes = batch.div_ceil(q_per_wg) as u32;
        unsafe {
            flash_attention_prefill_tiled_narrow_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(x_cubes, n_heads as u32, 1),
                CubeDim::new_1d(256),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                pos_start as u32,
                batch as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                row_stride_u32 as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                head_dim,
                elems_per_lane,
            );
        }
        dev.record_launch();
        return;
    }
    let plane_dim = dev.plane_size_min as usize;
    let kv_span = (pos_start + 1).min(if cfg.window_size > 0 {
        cfg.window_size
    } else {
        usize::MAX
    });
    let owned_split: GpuBuffer;
    let eff_split_buf = if split_buf.is_some() {
        split_buf
    } else if batch == 1 && kv_span >= 128 {
        let splits_needed = if kv_span > 4096 {
            32usize
        } else if kv_span >= 1024 {
            16usize
        } else {
            8usize
        };
        owned_split = dev.empty_f32(n_heads * splits_needed * (head_dim + 2));
        Some(&owned_split)
    } else {
        None
    };
    if head_dim == 4 * plane_dim || head_dim == 8 * plane_dim || head_dim == 16 * plane_dim {
        let words_per_lane = (head_dim / (4 * plane_dim)) as u32;
        if batch == 1
            && let Some((sb, split_kv)) = choose_split_kv(kv_span, n_heads, head_dim, eff_split_buf)
        {
            launch_split_kv_pass1(
                dev,
                q,
                block_table,
                k_cache,
                v_cache,
                sinks_buf,
                sb,
                pos_start,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                row_stride_u32,
                cfg,
                has_sinks,
                kv_q8,
                words_per_lane,
                split_kv,
            );
            unsafe {
                flash_attention_split_reduce_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, 1, 1),
                    CubeDim::new_1d(dev.plane_size_min),
                    sb.as_arg(),
                    out.as_arg(),
                    n_heads as u32,
                    head_dim as u32,
                    words_per_lane,
                    split_kv,
                );
            }
            dev.record_launch();
            return;
        }
        unsafe {
            flash_attention_plane_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, n_heads as u32, 1),
                CubeDim::new_1d(dev.plane_size_min),
                q.as_arg(),
                block_table.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                0u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                words_per_lane,
                false,
            );
        }
        dev.record_launch();
        return;
    }
    if plane_dim >= 32 && (head_dim == plane_dim || head_dim == 2 * plane_dim) {
        let elems_per_lane = (head_dim / plane_dim) as u32;
        if batch == 1
            && let Some((sb, split_kv)) = choose_split_kv(kv_span, n_heads, head_dim, eff_split_buf)
        {
            if elems_per_lane == 2u32
                && n_heads.is_multiple_of(n_kv_heads)
                && (n_heads / n_kv_heads).is_multiple_of(4)
            {
                unsafe {
                    flash_attention_split_kv_gqa4_w64_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static((n_heads / 4) as u32, split_kv, 1),
                        CubeDim::new_1d(dev.plane_size_min),
                        q.as_arg(),
                        block_table.as_arg(),
                        k_cache.as_arg(),
                        v_cache.as_arg(),
                        sinks_buf.as_arg(),
                        sb.as_arg(),
                        pos_start as u32,
                        n_heads as u32,
                        n_kv_heads as u32,
                        head_dim as u32,
                        block_size as u32,
                        row_stride_u32 as u32,
                        cfg.window_size as u32,
                        cfg.scale,
                        has_sinks,
                        kv_q8,
                        split_kv,
                    );
                }
            } else {
                unsafe {
                    flash_attention_split_kv_narrow_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static(n_heads as u32, split_kv, 1),
                        CubeDim::new_1d(dev.plane_size_min),
                        q.as_arg(),
                        block_table.as_arg(),
                        k_cache.as_arg(),
                        v_cache.as_arg(),
                        sinks_buf.as_arg(),
                        sb.as_arg(),
                        pos_start as u32,
                        n_heads as u32,
                        n_kv_heads as u32,
                        head_dim as u32,
                        block_size as u32,
                        row_stride_u32 as u32,
                        cfg.window_size as u32,
                        cfg.scale,
                        has_sinks,
                        kv_q8,
                        elems_per_lane,
                        split_kv,
                    );
                }
            }
            dev.record_launch();
            unsafe {
                flash_attention_split_reduce_narrow_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, 1, 1),
                    CubeDim::new_1d(dev.plane_size_min),
                    sb.as_arg(),
                    out.as_arg(),
                    head_dim as u32,
                    elems_per_lane,
                    split_kv,
                );
            }
            dev.record_launch();
            return;
        }
        unsafe {
            flash_attention_plane_narrow_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, n_heads as u32, 1),
                CubeDim::new_1d(dev.plane_size_min),
                q.as_arg(),
                block_table.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                0u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                elems_per_lane,
                false,
            );
        }
        dev.record_launch();
        return;
    }
    let cube_dim = (head_dim as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        flash_attention_ex_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            block_table.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            sinks_buf.as_arg(),
            out.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            0u32,
            cfg.window_size as u32,
            cfg.scale,
            has_sinks,
            kv_q8,
            false,
        );
    }
    dev.record_launch();
}

/// Multi-slot batched decode attention (`B <= MAX_SPEC_VERIFY_K`) reading per-slot `block_tables`
/// and `seq_lens`. Supports `F16`/`Q8_0` KV cache, sliding window, sinks, and `head_dim <= 512`.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_decode_batched(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_tables: &GpuBuffer,
    seq_lens: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    max_blocks: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    let has_sinks = cfg.sinks.is_some();
    let sinks_buf = cfg.sinks.unwrap_or(q);
    let plane_dim = dev.plane_size_min as usize;
    if plane_dim >= 8
        && (head_dim == 4 * plane_dim || head_dim == 8 * plane_dim || head_dim == 16 * plane_dim)
    {
        let words_per_lane = (head_dim / (4 * plane_dim)) as u32;
        unsafe {
            flash_attention_plane_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, n_heads as u32, 1),
                CubeDim::new_1d(dev.plane_size_min),
                q.as_arg(),
                block_tables.as_arg(),
                seq_lens.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                0u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                max_blocks as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                words_per_lane,
                true,
            );
        }
        dev.record_launch();
        return;
    }
    if plane_dim >= 8 && (head_dim == plane_dim || head_dim == 2 * plane_dim) {
        let elems_per_lane = (head_dim / plane_dim) as u32;
        unsafe {
            flash_attention_plane_narrow_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, n_heads as u32, 1),
                CubeDim::new_1d(dev.plane_size_min),
                q.as_arg(),
                block_tables.as_arg(),
                seq_lens.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                0u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                max_blocks as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                elems_per_lane,
                true,
            );
        }
        dev.record_launch();
        return;
    }
    let cube_dim = (head_dim as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        flash_attention_ex_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            block_tables.as_arg(),
            seq_lens.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            sinks_buf.as_arg(),
            out.as_arg(),
            0u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            max_blocks as u32,
            cfg.window_size as u32,
            cfg.scale,
            has_sinks,
            kv_q8,
            true,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn flash_attention_decode_q8_1(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out_qs: &GpuBuffer,
    out_scales: &GpuBuffer,
    split_buf: Option<&GpuBuffer>,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) -> bool {
    let plane_dim = dev.plane_size_min as usize;
    if plane_dim < 8
        || (head_dim != 4 * plane_dim && head_dim != 8 * plane_dim && head_dim != 16 * plane_dim)
    {
        return false;
    }
    let has_sinks = cfg.sinks.is_some();
    let sinks_buf = cfg.sinks.unwrap_or(q);
    let words_per_lane = (head_dim / (4 * plane_dim)) as u32;
    let kv_span = (pos_start + 1).min(if cfg.window_size > 0 {
        cfg.window_size
    } else {
        usize::MAX
    });
    if let Some((sb, split_kv)) = choose_split_kv(kv_span, n_heads, head_dim, split_buf) {
        launch_split_kv_pass1(
            dev,
            q,
            block_table,
            k_cache,
            v_cache,
            sinks_buf,
            sb,
            pos_start,
            n_heads,
            n_kv_heads,
            head_dim,
            block_size,
            row_stride_u32,
            cfg,
            has_sinks,
            kv_q8,
            words_per_lane,
            split_kv,
        );
        unsafe {
            flash_attention_split_reduce_q8_1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_heads as u32, 1, 1),
                CubeDim::new_1d(dev.plane_size_min),
                sb.as_arg(),
                out_qs.as_arg(),
                out_scales.as_arg(),
                head_dim as u32,
                words_per_lane,
                split_kv,
            );
        }
        dev.record_launch();
        return true;
    }

    unsafe {
        flash_attention_plane_q8_1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_heads as u32, 1, 1),
            CubeDim::new_1d(dev.plane_size_min),
            q.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            sinks_buf.as_arg(),
            out_qs.as_arg(),
            out_scales.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            cfg.window_size as u32,
            cfg.scale,
            has_sinks,
            kv_q8,
            words_per_lane,
        );
    }
    dev.record_launch();
    true
}

#[allow(clippy::too_many_arguments)]
pub fn flash_attention_with_split(
    dev: &UmaDevice,
    q: &GpuBuffer,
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
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
) {
    flash_attention_ex_with_split(
        dev,
        q,
        block_table,
        k_cache,
        v_cache,
        out,
        split_buf,
        pos_start,
        batch,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        row_stride_u32,
        kv_q8,
        AttnConfig::standard(head_dim),
    );
}

#[allow(clippy::too_many_arguments)]
pub fn flash_attention(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
) {
    flash_attention_ex(
        dev,
        q,
        block_table,
        k_cache,
        v_cache,
        out,
        pos_start,
        batch,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        row_stride_u32,
        kv_q8,
        AttnConfig::standard(head_dim),
    );
}
