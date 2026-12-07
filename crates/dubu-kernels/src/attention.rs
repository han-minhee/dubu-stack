use cubecl::prelude::*;

use crate::backend::{GpuBuffer, UmaDevice};
use crate::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};

const MAX_PLANES: usize = 32;

#[cube]
fn read_kv_pair(
    cache: &[u32],
    row_base: usize,
    d_even: usize,
    q8_off: usize,
    in_sub_w: usize,
    shift_bits: u32,
    #[comptime] kv_q8: bool,
) -> Vector<f32, Const<2>> {
    let mut out = Vector::<f32, Const<2>>::empty();
    if kv_q8 {
        let sc = unpack_f16_lo(cache[row_base + q8_off]);
        let w = cache[row_base + q8_off + 1usize + in_sub_w];
        out.insert(0usize, sc * sign_extend_i8(w >> shift_bits));
        out.insert(1usize, sc * sign_extend_i8(w >> (shift_bits + 8u32)));
        out
    } else {
        let w = cache[row_base + d_even / 2usize];
        out.insert(0usize, unpack_f16_lo(w));
        out.insert(1usize, unpack_f16_hi(w));
        out
    }
}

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

#[cube]
fn write_q8_1_vec4(
    out_qs: &mut [u32],
    out_scales: &mut [f32],
    elem_off: usize,
    lane: usize,
    v: Vector<f32, Const<4>>,
) {
    let mut m = f32::max(
        f32::max(f32::abs(v.extract(0usize)), f32::abs(v.extract(1usize))),
        f32::max(f32::abs(v.extract(2usize)), f32::abs(v.extract(3usize))),
    );
    m = f32::max(m, plane_shuffle_xor(m, 1u32));
    m = f32::max(m, plane_shuffle_xor(m, 2u32));
    m = f32::max(m, plane_shuffle_xor(m, 4u32));

    let d = m / 127.0f32;
    let inv_d = select(m > 0.0f32, 127.0f32 / m, 0.0f32);
    if (lane % 8usize) == 0usize {
        out_scales[elem_off / 32usize] = d;
    }

    let q0 = i32::cast_from(f32::clamp(
        f32::round(v.extract(0usize) * inv_d),
        -127.0f32,
        127.0f32,
    ));
    let q1 = i32::cast_from(f32::clamp(
        f32::round(v.extract(1usize) * inv_d),
        -127.0f32,
        127.0f32,
    ));
    let q2 = i32::cast_from(f32::clamp(
        f32::round(v.extract(2usize) * inv_d),
        -127.0f32,
        127.0f32,
    ));
    let q3 = i32::cast_from(f32::clamp(
        f32::round(v.extract(3usize) * inv_d),
        -127.0f32,
        127.0f32,
    ));
    let packed = (u32::reinterpret(q0) & 0xFFu32)
        | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
        | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
        | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
    out_qs[elem_off / 4usize] = packed;
}

/// Zero-barrier single-plane online-softmax FlashAttention for `batch == 1` emitting `Q8_1` directly.
#[cube(launch_unchecked)]
fn flash_attention_plane_q8_1_kernel(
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

#[cube]
fn load_sh_vec4(buf: &[f32], off: usize) -> Vector<f32, Const<4>> {
    let mut v = Vector::<f32, Const<4>>::empty();
    v.insert(0usize, buf[off]);
    v.insert(1usize, buf[off + 1usize]);
    v.insert(2usize, buf[off + 2usize]);
    v.insert(3usize, buf[off + 3usize]);
    v
}

#[cube]
fn write_out_vec4(out: &mut [f32], off: usize, v: Vector<f32, Const<4>>) {
    out[off] = v.extract(0usize);
    out[off + 1usize] = v.extract(1usize);
    out[off + 2usize] = v.extract(2usize);
    out[off + 3usize] = v.extract(3usize);
}

#[cube]
fn vec4_dot(a: Vector<f32, Const<4>>, b: Vector<f32, Const<4>>) -> f32 {
    let prod = a * b;
    prod.extract(0usize) + prod.extract(1usize) + prod.extract(2usize) + prod.extract(3usize)
}

/// Q-tiled Multi-Plane Prefill FlashAttention (`CubeDim::new_1d(256)`, 2 Q tokens/plane, `BC = 4`).
/// Cooperatively loads and dequantizes `4` K/V rows into shared memory (`8–16 KiB` LDS -> 4 WGs/CU)
/// so `8` (Wave64) or `16` (Wave32) Q tokens reuse every KV block without redundant dequantization.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn flash_attention_prefill_tiled_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    out: &mut [f32],
    pos_start: u32,
    batch: u32,
    n_heads: u32,
    n_kv_heads: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] hd_c: usize,
    #[comptime] words_per_lane: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let pd = PLANE_DIM as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let q_per_wg = n_planes * 2usize;

    let wg_b_base = (CUBE_POS_X as usize) * q_per_wg;
    let b_a = wg_b_base + p * 2usize;
    let b_b = b_a + 1usize;
    let batch_u = batch as usize;
    let va = b_a < batch_u;
    let vb = b_b < batch_u;

    let h = CUBE_POS_Y as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let pos_s = pos_start as usize;
    let win = window_size as usize;
    let bs = block_size as usize;
    let r_stride = row_stride_u32 as usize;

    let b_end = select(
        wg_b_base + q_per_wg < batch_u,
        wg_b_base + q_per_wg,
        batch_u,
    );
    let b_last = b_end - 1usize;
    let kv_max = pos_s + b_last + 1usize;
    let kv_first = pos_s + wg_b_base + 1usize;
    let t_min = if win > 0usize && kv_first > win {
        kv_first - win
    } else {
        0usize
    };

    let kv_len_a = pos_s + b_a + 1usize;
    let kv_len_b = pos_s + b_b + 1usize;
    let t_start_a = if win > 0usize && kv_len_a > win {
        kv_len_a - win
    } else {
        0usize
    };
    let t_start_b = if win > 0usize && kv_len_b > win {
        kv_len_b - win
    } else {
        0usize
    };

    let d0 = lane * 4usize;
    let d1 = (lane + pd) * 4usize;
    let d2 = (lane + pd * 2usize) * 4usize;
    let d3 = (lane + pd * 3usize) * 4usize;

    let qa_base = (b_a * nh + h) * hd_c;
    let qb_base = (b_b * nh + h) * hd_c;

    let mut qva0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut qva1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut qva2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut qva3 = Vector::<f32, Const<4>>::new(0.0f32);
    if va {
        qva0 = load_sh_vec4(q, qa_base + d0);
        if words_per_lane >= 2u32 {
            qva1 = load_sh_vec4(q, qa_base + d1);
        }
        if words_per_lane == 4u32 {
            qva2 = load_sh_vec4(q, qa_base + d2);
            qva3 = load_sh_vec4(q, qa_base + d3);
        }
    }

    let mut qvb0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut qvb1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut qvb2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut qvb3 = Vector::<f32, Const<4>>::new(0.0f32);
    if vb {
        qvb0 = load_sh_vec4(q, qb_base + d0);
        if words_per_lane >= 2u32 {
            qvb1 = load_sh_vec4(q, qb_base + d1);
        }
        if words_per_lane == 4u32 {
            qvb2 = load_sh_vec4(q, qb_base + d2);
            qvb3 = load_sh_vec4(q, qb_base + d3);
        }
    }

    let mut m_a = f32::new(-1.0e30_f32);
    let mut l_a = f32::new(0.0f32);
    let mut m_b = f32::new(-1.0e30_f32);
    let mut l_b = f32::new(0.0f32);
    if has_sinks {
        let sk = sinks[h];
        m_a = sk;
        l_a = 1.0f32;
        m_b = sk;
        l_b = 1.0f32;
    }
    let mut acc_a0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc_a1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc_a2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc_a3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc_b0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc_b1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc_b2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc_b3 = Vector::<f32, Const<4>>::new(0.0f32);

    let sh_elems = comptime!(4usize * hd_c);
    let mut sh_k = Shared::<[f32]>::new_slice(sh_elems);
    let mut sh_v = Shared::<[f32]>::new_slice(sh_elems);
    let kv_vec4_per_row = comptime!(hd_c / 4usize);
    let n_load_passes = comptime!((4usize * kv_vec4_per_row) / 256usize);

    let mut t_blk = t_min;
    while t_blk < kv_max {
        #[unroll]
        for pass in 0..n_load_passes {
            let item = tid + pass * 256usize;
            let row_k = item / kv_vec4_per_row;
            let v_col = item % kv_vec4_per_row;
            let t = t_blk + row_k;
            let d_col = v_col * 4usize;
            let sh_off = row_k * hd_c + d_col;
            if t < kv_max {
                let blk_idx = t / bs;
                let slot = t % bs;
                let phys_blk = block_table[blk_idx] as usize;
                let row_base = ((phys_blk * bs + slot) * nkv + kv_h) * r_stride;
                let q8_sub = d_col / 32usize;
                let in_sub_w = (d_col % 32usize) / 4usize;
                let q8_off = q8_sub * 9usize;
                let kv = read_kv_vec4(k_cache, row_base, d_col, q8_off, in_sub_w, kv_q8);
                let vv = read_kv_vec4(v_cache, row_base, d_col, q8_off, in_sub_w, kv_q8);
                sh_k[sh_off] = kv.extract(0usize);
                sh_k[sh_off + 1usize] = kv.extract(1usize);
                sh_k[sh_off + 2usize] = kv.extract(2usize);
                sh_k[sh_off + 3usize] = kv.extract(3usize);
                sh_v[sh_off] = vv.extract(0usize);
                sh_v[sh_off + 1usize] = vv.extract(1usize);
                sh_v[sh_off + 2usize] = vv.extract(2usize);
                sh_v[sh_off + 3usize] = vv.extract(3usize);
            } else {
                sh_k[sh_off] = 0.0f32;
                sh_k[sh_off + 1usize] = 0.0f32;
                sh_k[sh_off + 2usize] = 0.0f32;
                sh_k[sh_off + 3usize] = 0.0f32;
                sh_v[sh_off] = 0.0f32;
                sh_v[sh_off + 1usize] = 0.0f32;
                sh_v[sh_off + 2usize] = 0.0f32;
                sh_v[sh_off + 3usize] = 0.0f32;
            }
        }
        sync_cube();

        #[unroll]
        for k_step in 0..4usize {
            let t = t_blk + k_step;
            let row_sh = k_step * hd_c;
            let kv0 = load_sh_vec4(&sh_k, row_sh + d0);
            let mut local_dot_a = vec4_dot(qva0, kv0);
            let mut local_dot_b = vec4_dot(qvb0, kv0);
            if words_per_lane >= 2u32 {
                let kv1 = load_sh_vec4(&sh_k, row_sh + d1);
                local_dot_a += vec4_dot(qva1, kv1);
                local_dot_b += vec4_dot(qvb1, kv1);
            }
            if words_per_lane == 4u32 {
                let kv2 = load_sh_vec4(&sh_k, row_sh + d2);
                let kv3 = load_sh_vec4(&sh_k, row_sh + d3);
                local_dot_a += vec4_dot(qva2, kv2) + vec4_dot(qva3, kv3);
                local_dot_b += vec4_dot(qvb2, kv2) + vec4_dot(qvb3, kv3);
            }

            let score_a = plane_sum(local_dot_a) * scale;
            let score_b = plane_sum(local_dot_b) * scale;

            let vv0 = load_sh_vec4(&sh_v, row_sh + d0);
            let vv1 = if words_per_lane >= 2u32 {
                load_sh_vec4(&sh_v, row_sh + d1)
            } else {
                Vector::new(0.0f32)
            };
            let vv2 = if words_per_lane == 4u32 {
                load_sh_vec4(&sh_v, row_sh + d2)
            } else {
                Vector::new(0.0f32)
            };
            let vv3 = if words_per_lane == 4u32 {
                load_sh_vec4(&sh_v, row_sh + d3)
            } else {
                Vector::new(0.0f32)
            };

            let valid_a = va && t >= t_start_a && t < kv_len_a;
            if valid_a {
                let m_new = f32::max(m_a, score_a);
                let alpha = f32::exp(m_a - m_new);
                let p_w = f32::exp(score_a - m_new);
                let va_v = Vector::new(alpha);
                let vp_v = Vector::new(p_w);
                acc_a0 = fma(vp_v, vv0, acc_a0 * va_v);
                if words_per_lane >= 2u32 {
                    acc_a1 = fma(vp_v, vv1, acc_a1 * va_v);
                }
                if words_per_lane == 4u32 {
                    acc_a2 = fma(vp_v, vv2, acc_a2 * va_v);
                    acc_a3 = fma(vp_v, vv3, acc_a3 * va_v);
                }
                l_a = l_a * alpha + p_w;
                m_a = m_new;
            }

            let valid_b = vb && t >= t_start_b && t < kv_len_b;
            if valid_b {
                let m_new = f32::max(m_b, score_b);
                let alpha = f32::exp(m_b - m_new);
                let p_w = f32::exp(score_b - m_new);
                let va_v = Vector::new(alpha);
                let vp_v = Vector::new(p_w);
                acc_b0 = fma(vp_v, vv0, acc_b0 * va_v);
                if words_per_lane >= 2u32 {
                    acc_b1 = fma(vp_v, vv1, acc_b1 * va_v);
                }
                if words_per_lane == 4u32 {
                    acc_b2 = fma(vp_v, vv2, acc_b2 * va_v);
                    acc_b3 = fma(vp_v, vv3, acc_b3 * va_v);
                }
                l_b = l_b * alpha + p_w;
                m_b = m_new;
            }
        }
        sync_cube();
        t_blk += 4usize;
    }

    if va {
        let inv_la = Vector::new(1.0f32 / l_a);
        write_out_vec4(out, qa_base + d0, acc_a0 * inv_la);
        if words_per_lane >= 2u32 {
            write_out_vec4(out, qa_base + d1, acc_a1 * inv_la);
        }
        if words_per_lane == 4u32 {
            write_out_vec4(out, qa_base + d2, acc_a2 * inv_la);
            write_out_vec4(out, qa_base + d3, acc_a3 * inv_la);
        }
    }
    if vb {
        let inv_lb = Vector::new(1.0f32 / l_b);
        write_out_vec4(out, qb_base + d0, acc_b0 * inv_lb);
        if words_per_lane >= 2u32 {
            write_out_vec4(out, qb_base + d1, acc_b1 * inv_lb);
        }
        if words_per_lane == 4u32 {
            write_out_vec4(out, qb_base + d2, acc_b2 * inv_lb);
            write_out_vec4(out, qb_base + d3, acc_b3 * inv_lb);
        }
    }
}

/// Pass 1 of Split-KV FlashDecoding (`batch == 1`): computes partial `(acc, m_s, l_s)` per KV slice.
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
fn flash_attention_split_reduce_kernel(
    split_buf: &[f32],
    out: &mut [f32],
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

/// Pass 1 of Split-KV FlashDecoding (`batch == 1`) pairing 2 GQA heads sharing one `kv_h`.
#[cube(launch_unchecked)]
fn flash_attention_split_kv_pair_kernel(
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
    let mut qva1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut qvb1 = Vector::<f32, Const<4>>::new(0.0f32);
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
    let mut accb0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut accb1 = Vector::<f32, Const<4>>::new(0.0f32);

    let sub0 = d0 / 32usize;
    let in_sub_w0 = (d0 % 32usize) / 4usize;
    let q8_off0 = sub0 * 9usize;
    let sub1 = d1 / 32usize;
    let in_sub_w1 = (d1 % 32usize) / 4usize;
    let q8_off1 = sub1 * 9usize;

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
    if lane == 0usize {
        split_buf[slot_a + hd] = ma;
        split_buf[slot_a + hd + 1usize] = la;
        split_buf[slot_b + hd] = mb;
        split_buf[slot_b + hd + 1usize] = lb;
    }
}

/// Pass 2 of Split-KV FlashDecoding emitting quantized `Q8_1` directly into `(out_qs, out_scales)`.
#[cube(launch_unchecked)]
fn flash_attention_split_reduce_q8_1_kernel(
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

    let inv_l = Vector::new(1.0f32 / l_global);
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

/// Zero-barrier single-plane online-softmax FlashAttention for narrow head dims (`head_dim == plane_dim`
/// or `2 * plane_dim`, i.e., `head_dim = 64` or `128` on Wave64, or `64` on Wave32).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn flash_attention_plane_narrow_kernel(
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
    #[comptime] elems_per_lane: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let kv_len = (pos_start as usize) + b + 1usize;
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

    for t in t_start..kv_len {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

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
    }

    let inv_l = 1.0f32 / l_i;
    out[q_base + d0] = acc0 * inv_l;
    if elems_per_lane == 2u32 {
        out[q_base + d0 + 1usize] = acc1 * inv_l;
    }
}

/// Pass 1 of Split-KV FlashDecoding for narrow head dims (`head_dim == plane_dim` or `2 * plane_dim`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn flash_attention_split_kv_narrow_kernel(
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

    if s_start < s_end {
        for t in s_start..s_end {
            let blk_idx = t / (block_size as usize);
            let slot = t % (block_size as usize);
            let phys_blk = block_table[blk_idx] as usize;
            let row_base = ((phys_blk * (block_size as usize) + slot) * nkv + kv_h)
                * (row_stride_u32 as usize);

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

/// Pass 2 of Split-KV FlashDecoding for narrow head dims (`elems_per_lane` in `{1, 2}`).
#[cube(launch_unchecked)]
fn flash_attention_split_reduce_narrow_kernel(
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

/// Q-tiled Multi-Plane Prefill FlashAttention for `head_dim == 64` (`bc=16`) or `128` (`bc=8`).
/// Keeps LDS at `8 KiB` (`1024 * 4B * 2`) with `1` cooperative load pass per KV tile.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn flash_attention_prefill_tiled_narrow_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    out: &mut [f32],
    pos_start: u32,
    batch: u32,
    n_heads: u32,
    n_kv_heads: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] hd_c: usize,
    #[comptime] elems_per_lane: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let q_per_wg = n_planes * 2usize;

    let wg_b_base = (CUBE_POS_X as usize) * q_per_wg;
    let b_a = wg_b_base + p * 2usize;
    let b_b = b_a + 1usize;
    let batch_u = batch as usize;
    let va = b_a < batch_u;
    let vb = b_b < batch_u;

    let h = CUBE_POS_Y as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let pos_s = pos_start as usize;
    let win = window_size as usize;
    let bs = block_size as usize;
    let r_stride = row_stride_u32 as usize;

    let b_end = select(
        wg_b_base + q_per_wg < batch_u,
        wg_b_base + q_per_wg,
        batch_u,
    );
    let b_last = b_end - 1usize;
    let kv_max = pos_s + b_last + 1usize;
    let kv_first = pos_s + wg_b_base + 1usize;
    let t_min = if win > 0usize && kv_first > win {
        kv_first - win
    } else {
        0usize
    };

    let kv_len_a = pos_s + b_a + 1usize;
    let kv_len_b = pos_s + b_b + 1usize;
    let t_start_a = if win > 0usize && kv_len_a > win {
        kv_len_a - win
    } else {
        0usize
    };
    let t_start_b = if win > 0usize && kv_len_b > win {
        kv_len_b - win
    } else {
        0usize
    };

    let epl = elems_per_lane as usize;
    let d0 = lane * epl;
    let qa_base = (b_a * nh + h) * hd_c;
    let qb_base = (b_b * nh + h) * hd_c;

    let mut qa = Array::<f32>::new(4usize);
    let mut qb = Array::<f32>::new(4usize);
    #[unroll]
    for e in 0..epl {
        qa[e] = if va { q[qa_base + d0 + e] } else { 0.0f32 };
        qb[e] = if vb { q[qb_base + d0 + e] } else { 0.0f32 };
    }

    let mut m_a = f32::new(-1.0e30_f32);
    let mut l_a = f32::new(0.0f32);
    let mut m_b = f32::new(-1.0e30_f32);
    let mut l_b = f32::new(0.0f32);
    if has_sinks {
        let sk = sinks[h];
        m_a = sk;
        l_a = 1.0f32;
        m_b = sk;
        l_b = 1.0f32;
    }
    let mut acc_a = Array::<f32>::new(4usize);
    let mut acc_b = Array::<f32>::new(4usize);
    #[unroll]
    for e in 0..epl {
        acc_a[e] = 0.0f32;
        acc_b[e] = 0.0f32;
    }

    let bc = comptime!(1024usize / hd_c);
    let mut sh_k = Shared::<[f32]>::new_slice(1024usize);
    let mut sh_v = Shared::<[f32]>::new_slice(1024usize);
    let kv_vec4_per_row = comptime!(hd_c / 4usize);

    let mut t_blk = t_min;
    while t_blk < kv_max {
        let row_k = tid / kv_vec4_per_row;
        let v_col = tid % kv_vec4_per_row;
        let t = t_blk + row_k;
        let d_col = v_col * 4usize;
        let sh_off = row_k * hd_c + d_col;
        if t < kv_max {
            let blk_idx = t / bs;
            let slot = t % bs;
            let phys_blk = block_table[blk_idx] as usize;
            let row_base = ((phys_blk * bs + slot) * nkv + kv_h) * r_stride;
            let q8_sub = d_col / 32usize;
            let in_sub_w = (d_col % 32usize) / 4usize;
            let q8_off = q8_sub * 9usize;
            let kv = read_kv_vec4(k_cache, row_base, d_col, q8_off, in_sub_w, kv_q8);
            let vv = read_kv_vec4(v_cache, row_base, d_col, q8_off, in_sub_w, kv_q8);
            sh_k[sh_off] = kv.extract(0usize);
            sh_k[sh_off + 1usize] = kv.extract(1usize);
            sh_k[sh_off + 2usize] = kv.extract(2usize);
            sh_k[sh_off + 3usize] = kv.extract(3usize);
            sh_v[sh_off] = vv.extract(0usize);
            sh_v[sh_off + 1usize] = vv.extract(1usize);
            sh_v[sh_off + 2usize] = vv.extract(2usize);
            sh_v[sh_off + 3usize] = vv.extract(3usize);
        } else {
            sh_k[sh_off] = 0.0f32;
            sh_k[sh_off + 1usize] = 0.0f32;
            sh_k[sh_off + 2usize] = 0.0f32;
            sh_k[sh_off + 3usize] = 0.0f32;
            sh_v[sh_off] = 0.0f32;
            sh_v[sh_off + 1usize] = 0.0f32;
            sh_v[sh_off + 2usize] = 0.0f32;
            sh_v[sh_off + 3usize] = 0.0f32;
        }
        sync_cube();

        #[unroll]
        for k_step in 0..bc {
            let t = t_blk + k_step;
            let row_sh = k_step * hd_c + d0;
            let mut local_dot_a = 0.0f32;
            let mut local_dot_b = 0.0f32;
            #[unroll]
            for e in 0..epl {
                let kv_e = sh_k[row_sh + e];
                local_dot_a += qa[e] * kv_e;
                local_dot_b += qb[e] * kv_e;
            }
            let score_a = plane_sum(local_dot_a) * scale;
            let score_b = plane_sum(local_dot_b) * scale;

            let valid_a = va && t >= t_start_a && t < kv_len_a;
            if valid_a {
                let m_new = f32::max(m_a, score_a);
                let alpha = f32::exp(m_a - m_new);
                let p_w = f32::exp(score_a - m_new);
                #[unroll]
                for e in 0..epl {
                    acc_a[e] = fma(p_w, sh_v[row_sh + e], acc_a[e] * alpha);
                }
                l_a = l_a * alpha + p_w;
                m_a = m_new;
            }

            let valid_b = vb && t >= t_start_b && t < kv_len_b;
            if valid_b {
                let m_new = f32::max(m_b, score_b);
                let alpha = f32::exp(m_b - m_new);
                let p_w = f32::exp(score_b - m_new);
                #[unroll]
                for e in 0..epl {
                    acc_b[e] = fma(p_w, sh_v[row_sh + e], acc_b[e] * alpha);
                }
                l_b = l_b * alpha + p_w;
                m_b = m_new;
            }
        }
        sync_cube();
        t_blk += bc;
    }

    if va {
        let inv_la = 1.0f32 / l_a;
        #[unroll]
        for e in 0..epl {
            out[qa_base + d0 + e] = acc_a[e] * inv_la;
        }
    }
    if vb {
        let inv_lb = 1.0f32 / l_b;
        #[unroll]
        for e in 0..epl {
            out[qb_base + d0 + e] = acc_b[e] * inv_lb;
        }
    }
}

fn choose_split_kv(
    kv_span: usize,
    n_heads: usize,
    head_dim: usize,
    split_buf: Option<&GpuBuffer>,
) -> Option<(&GpuBuffer, u32)> {
    if kv_span < 64 {
        return None;
    }
    let sb = split_buf?;
    let desired = if kv_span > 8192 {
        32usize
    } else if kv_span > 2048 {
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
fn launch_split_kv_pass1(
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
    if batch >= 16
        && (head_dim == 256 || head_dim == 512)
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
    if head_dim == 4 * plane_dim || head_dim == 8 * plane_dim || head_dim == 16 * plane_dim {
        let words_per_lane = (head_dim / (4 * plane_dim)) as u32;
        if batch == 1
            && let Some((sb, split_kv)) = choose_split_kv(kv_span, n_heads, head_dim, split_buf)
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
    if plane_dim >= 32 && (head_dim == plane_dim || head_dim == 2 * plane_dim) {
        let elems_per_lane = (head_dim / plane_dim) as u32;
        if batch == 1
            && let Some((sb, split_kv)) = choose_split_kv(kv_span, n_heads, head_dim, split_buf)
        {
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
                elems_per_lane,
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

/// Barrier-free wave-64 sparse FlashAttention (`head_dim = 256`, 4 planes per WG, 4 dims/lane).
/// Avoids shared memory and workgroup barriers by reducing QK dot products with `plane_sum`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn sparse_flash_attention_plane256_kernel(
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
    let has_sinks = cfg.sinks.is_some();
    let sinks_buf = cfg.sinks.unwrap_or(q);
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
