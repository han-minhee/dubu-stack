use cubecl::prelude::*;

use crate::backend::{GpuBuffer, UmaDevice};
use crate::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};

const MAX_PLANES: usize = 32;
const SPLIT_KV: usize = 8;

#[cube]
fn read_kv_vec4(
    cache: &[u32],
    row_base: usize,
    d_base: usize,
    q8_off: usize,
    in_sub_w: usize,
    #[comptime] kv_q8: bool,
) -> Vector<f32, Const<4>> {
    let mut out = Vector::<f32, Const<4>>::empty();
    if kv_q8 {
        let sc = unpack_f16_lo(cache[row_base + q8_off]);
        let w = cache[row_base + q8_off + 1usize + in_sub_w];
        out.insert(0usize, sign_extend_i8(w));
        out.insert(1usize, sign_extend_i8(w >> 8u32));
        out.insert(2usize, sign_extend_i8(w >> 16u32));
        out.insert(3usize, sign_extend_i8(w >> 24u32));
        out * Vector::new(sc)
    } else {
        let wa = cache[row_base + d_base / 2usize];
        let wb = cache[row_base + d_base / 2usize + 1usize];
        out.insert(0usize, unpack_f16_lo(wa));
        out.insert(1usize, unpack_f16_hi(wa));
        out.insert(2usize, unpack_f16_lo(wb));
        out.insert(3usize, unpack_f16_hi(wb));
        out
    }
}

#[cube]
fn cube_dot_reduce(local_dot: f32, sh_planes: &mut Shared<[f32]>, n_planes: usize) -> f32 {
    let p_sum = plane_sum(local_dot);
    if UNIT_POS_PLANE == 0u32 {
        sh_planes[PLANE_POS as usize] = p_sum;
    }
    sync_cube();
    let mut dot = 0.0f32;
    for p in 0..n_planes {
        dot += sh_planes[p];
    }
    sync_cube();
    dot
}

/// Configuration for FlashAttention variants (custom scale, SWA window, per-head attention sinks).
#[derive(Clone, Copy)]
pub struct AttnConfig<'a> {
    pub scale: f32,
    /// `0` = full causal attention; `> 0` = sliding window over `[pos.saturating_sub(window - 1)..=pos]`.
    pub window_size: usize,
    /// Optional per-head learned sink logits `[n_heads]` added as `exp(sink)` to softmax denominator.
    pub sinks: Option<&'a GpuBuffer>,
}

impl<'a> AttnConfig<'a> {
    pub fn standard(head_dim: usize) -> Self {
        Self {
            scale: 1.0f32 / (head_dim as f32).sqrt(),
            window_size: 0,
            sinks: None,
        }
    }
}

#[cube]
fn read_kv_elem(cache: &[u32], row_base: usize, d: usize, #[comptime] kv_q8: bool) -> f32 {
    if !kv_q8 {
        let word = cache[row_base + d / 2usize];
        select(
            (d % 2usize) == 0usize,
            unpack_f16_lo(word),
            unpack_f16_hi(word),
        )
    } else {
        let sub = d / 32usize;
        let in_sub = d % 32usize;
        let sub_off = row_base + sub * 9usize;
        let scale = unpack_f16_lo(cache[sub_off]);
        let q_word = cache[sub_off + 1usize + in_sub / 4usize];
        let q8 = sign_extend_i8(q_word >> (((in_sub % 4usize) * 8usize) as u32));
        scale * q8
    }
}

/// Extended GQA Online-Softmax FlashAttention (`F16` / `Q8_0`, SWA, custom scale, attention sinks, `head_dim <= 512`).
#[cube(launch_unchecked)]
fn flash_attention_ex_kernel(
    q: &[f32],
    block_table: &[u32],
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
    window_size: u32,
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
    let kv_len = (pos_start as usize) + b + 1usize;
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
fn flash_attention_plane_kernel(
    q: &[f32],
    block_table: &[u32],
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
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] words_per_lane: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let gqa_group = nh / nkv;
    let kv_h = h / gqa_group;
    let kv_len = (pos_start as usize) + b + 1usize;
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

/// Pass 1 of Split-KV FlashDecoding (`batch == 1`, `SPLIT_KV = 8`): computes partial `(acc, m_s, l_s)` per KV slice.
#[cube(launch_unchecked)]
fn flash_attention_split_kv_kernel(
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
) {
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
    let chunk = total_len.div_ceil(SPLIT_KV);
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
    let slot_base = (h * SPLIT_KV + split_id) * split_stride;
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

/// Pass 2 of Split-KV FlashDecoding: merges the 8 partial split states with exact log-sum-exp rescaling.
#[cube(launch_unchecked)]
fn flash_attention_split_reduce_kernel(
    split_buf: &[f32],
    out: &mut [f32],
    head_dim: u32,
    #[comptime] words_per_lane: u32,
) {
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
    for s in 0..SPLIT_KV {
        let slot_base = (h * SPLIT_KV + s) * split_stride;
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
    for s in 0..SPLIT_KV {
        let slot_base = (h * SPLIT_KV + s) * split_stride;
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

    let inv_l = Vector::new(1.0f32 / l_global);
    let r0 = o0 * inv_l;
    let out_base = h * hd;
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

/// DeepSeek V4.1 CSA2 attention combining local sliding-window raw KV cache (paged F16/Q8_0,
/// where `K == V` tied latent) and selected compressed F32 KV latent rows `[n_comp, kv_dim]`.
#[cube(launch_unchecked)]
fn csa2_flash_attention_kernel(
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

/// Sparse Paged FlashAttention (shared by Qwen 4 QSA, DeepSeek V4.1 CSA2, and MiniMax M3.1 MSA).
///
/// `selected_pos` has layout `[batch, n_kv_heads_idx, max_selected]` (where `n_kv_heads_idx == 1`
/// when shared across all heads like QSA/CSA2, or `n_kv_heads` for per-GQA-head MSA).
/// `selected_counts` has layout `[batch * n_kv_heads_idx]`.
#[cube(launch_unchecked)]
fn sparse_flash_attention_kernel(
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
fn relpos_flash_attention_kernel(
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
    let plane_dim = dev.plane_size_min as usize;
    if head_dim == 4 * plane_dim || head_dim == 8 * plane_dim || head_dim == 16 * plane_dim {
        let words_per_lane = (head_dim / (4 * plane_dim)) as u32;
        let kv_span = (pos_start + 1).min(if cfg.window_size > 0 {
            cfg.window_size
        } else {
            usize::MAX
        });
        if batch == 1
            && kv_span >= 64
            && let Some(sb) = split_buf
            && sb.len >= SPLIT_KV * n_heads * (head_dim + 2)
        {
            unsafe {
                flash_attention_split_kv_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, SPLIT_KV as u32, 1),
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
                );
            }
            dev.record_launch();
            unsafe {
                flash_attention_split_reduce_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, 1, 1),
                    CubeDim::new_1d(dev.plane_size_min),
                    sb.as_arg(),
                    out.as_arg(),
                    head_dim as u32,
                    words_per_lane,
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
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                words_per_lane,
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
            cfg.window_size as u32,
            cfg.scale,
            has_sinks,
            kv_q8,
        );
    }
    dev.record_launch();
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
    let cube_dim = (head_dim as u32).max(dev.profile.plane_dim).min(256);
    let has_sinks = cfg.sinks.is_some();
    let sinks_buf = cfg.sinks.unwrap_or(q);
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
            rel_extent.saturating_sub(1) as u32,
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
    let cube_dim = (head_dim as u32).max(dev.profile.plane_dim).min(256);
    let has_sinks = cfg.sinks.is_some();
    let sinks_buf = cfg.sinks.unwrap_or(q);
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
