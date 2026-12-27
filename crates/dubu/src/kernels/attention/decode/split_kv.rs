use super::super::*;
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::unpack_f16_lo;

const LOG2_E: f32 = core::f32::consts::LOG2_E;

/// Minimum effective KV span at which batch-1 decode attention switches to
/// split-KV (see [`choose_split_kv`]). Batched verify attention stays single-pass,
/// so speculative verification near or past this span can diverge numerically.
pub(crate) const SPLIT_KV_MIN_KV_SPAN: usize = 64;

/// Quantize one lane's 4 `f32` query elements into packed signed `i8x4` plus the shared
/// 32-element subblock scale (each 8 consecutive lanes form one `Q8_0`-compatible subblock).
#[cube]
fn quantize_q8_subblock_lane(v: Vector<f32, Const<4>>) -> (u32, f32) {
    let mut m = f32::max(
        f32::max(f32::abs(v.extract(0usize)), f32::abs(v.extract(1usize))),
        f32::max(f32::abs(v.extract(2usize)), f32::abs(v.extract(3usize))),
    );
    m = f32::max(m, plane_shuffle_xor(m, 1u32));
    m = f32::max(m, plane_shuffle_xor(m, 2u32));
    m = f32::max(m, plane_shuffle_xor(m, 4u32));
    let d = m / 127.0f32;
    let inv_d = select(m > 0.0f32, 127.0f32 / m, 0.0f32);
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
    (packed, d)
}

/// Pass 1 of Split-KV FlashDecoding (`batch == 1`) in `log2` domain with guarded rescaling
/// and optional native `dp4a` Q8 KV scoring.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn flash_attention_split_kv_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    positions: &[u32],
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
    #[comptime] kv_q8_dp4a: bool,
    #[comptime] pack_splits: bool,
    #[comptime] indirect_pos: bool,
    #[comptime] words_per_lane: u32,
    #[comptime] split_kv: u32,
) {
    let split_kv_u = comptime!(split_kv as usize);
    let h = CUBE_POS_X as usize;
    let split_id = if comptime!(pack_splits) {
        (CUBE_POS_Y as usize) * 4usize + (PLANE_POS as usize)
    } else {
        CUBE_POS_Y as usize
    };
    let lane = if comptime!(pack_splits) {
        UNIT_POS_PLANE as usize
    } else {
        UNIT_POS_X as usize
    };
    let pd = if comptime!(pack_splits) {
        PLANE_DIM as usize
    } else {
        CUBE_DIM_X as usize
    };
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let pos_eff = if comptime!(indirect_pos) {
        positions[0usize]
    } else {
        pos_start
    };
    let kv_len = (pos_eff as usize) + 1usize;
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
    let scale_log2 = scale * LOG2_E;

    let q_base = h * hd;
    let d0 = lane * 4usize;
    let qv0 = load_sh_vec4(q, q_base + d0);
    let d1 = (lane + pd) * 4usize;
    let mut qv1 = Vector::<f32, Const<4>>::new(0.0f32);
    if words_per_lane >= 2u32 {
        qv1 = load_sh_vec4(q, q_base + d1);
    }
    let d2 = (lane + pd * 2usize) * 4usize;
    let d3 = (lane + pd * 3usize) * 4usize;
    let mut qv2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut qv3 = Vector::<f32, Const<4>>::new(0.0f32);
    if words_per_lane == 4u32 {
        qv2 = load_sh_vec4(q, q_base + d2);
        qv3 = load_sh_vec4(q, q_base + d3);
    }

    let mut qq0 = 0u32;
    let mut qs0 = 0.0f32;
    let mut qq1 = 0u32;
    let mut qs1 = 0.0f32;
    let mut qq2 = 0u32;
    let mut qs2 = 0.0f32;
    let mut qq3 = 0u32;
    let mut qs3 = 0.0f32;
    if comptime!(kv_q8_dp4a) {
        let (p0, s0) = quantize_q8_subblock_lane(qv0);
        qq0 = p0;
        qs0 = s0;
        if words_per_lane >= 2u32 {
            let (p1, s1) = quantize_q8_subblock_lane(qv1);
            qq1 = p1;
            qs1 = s1;
        }
        if words_per_lane == 4u32 {
            let (p2, s2) = quantize_q8_subblock_lane(qv2);
            let (p3, s3) = quantize_q8_subblock_lane(qv3);
            qq2 = p2;
            qs2 = s2;
            qq3 = p3;
            qs3 = s3;
        }
    }

    let mut m_i = f32::new(-1.0e30);
    let mut l_i = f32::new(0.0);
    if has_sinks && split_id == 0usize {
        m_i = sinks[h] * LOG2_E;
        l_i = f32::new(1.0);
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
                let mut local_dot = if comptime!(kv_q8_dp4a) {
                    let sc = unpack_f16_lo(k_cache[row_base + q8_off0]);
                    let kw = k_cache[row_base + q8_off0 + 1usize + in_sub_w0];
                    f32::cast_from(dp4a(i32::reinterpret(kw), i32::reinterpret(qq0), 0i32))
                        * (sc * qs0)
                } else {
                    vec4_dot(
                        qv0,
                        read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8),
                    )
                };
                if words_per_lane >= 2u32 {
                    local_dot += if comptime!(kv_q8_dp4a) {
                        let sc = unpack_f16_lo(k_cache[row_base + q8_off1]);
                        let kw = k_cache[row_base + q8_off1 + 1usize + in_sub_w1];
                        f32::cast_from(dp4a(i32::reinterpret(kw), i32::reinterpret(qq1), 0i32))
                            * (sc * qs1)
                    } else {
                        vec4_dot(
                            qv1,
                            read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8),
                        )
                    };
                }
                if words_per_lane == 4u32 {
                    if comptime!(kv_q8_dp4a) {
                        let sc2 = unpack_f16_lo(k_cache[row_base + q8_off2]);
                        let kw2 = k_cache[row_base + q8_off2 + 1usize + in_sub_w2];
                        let sc3 = unpack_f16_lo(k_cache[row_base + q8_off3]);
                        let kw3 = k_cache[row_base + q8_off3 + 1usize + in_sub_w3];
                        local_dot += f32::cast_from(dp4a(
                            i32::reinterpret(kw2),
                            i32::reinterpret(qq2),
                            0i32,
                        )) * (sc2 * qs2)
                            + f32::cast_from(dp4a(
                                i32::reinterpret(kw3),
                                i32::reinterpret(qq3),
                                0i32,
                            )) * (sc3 * qs3);
                    } else {
                        local_dot += vec4_dot(
                            qv2,
                            read_kv_vec4(k_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8),
                        ) + vec4_dot(
                            qv3,
                            read_kv_vec4(k_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8),
                        );
                    }
                }

                let score = plane_sum(local_dot) * scale_log2;
                let m_new = f32::max(m_i, score);
                let alpha = f32::exp2(m_i - m_new);
                let p = f32::exp2(score - m_new);
                let va = Vector::new(alpha);
                let vp = Vector::new(p);
                let v0 = read_kv_vec4(v_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
                acc0 = fma(vp, v0, acc0 * va);
                if words_per_lane >= 2u32 {
                    let v1 = read_kv_vec4(v_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
                    acc1 = fma(vp, v1, acc1 * va);
                }
                if words_per_lane == 4u32 {
                    let v2 = read_kv_vec4(v_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8);
                    let v3 = read_kv_vec4(v_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8);
                    acc2 = fma(vp, v2, acc2 * va);
                    acc3 = fma(vp, v3, acc3 * va);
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
    store_sh_vec4(split_buf, slot_base + d0, acc0);
    if words_per_lane >= 2u32 {
        store_sh_vec4(split_buf, slot_base + d1, acc1);
    }
    if words_per_lane == 4u32 {
        store_sh_vec4(split_buf, slot_base + d2, acc2);
        store_sh_vec4(split_buf, slot_base + d3, acc3);
    }
    if lane == 0usize {
        split_buf[slot_base + hd] = m_i;
        split_buf[slot_base + hd + 1usize] = l_i;
    }
}

#[cube]
fn split_reduce_impl(
    split_buf: &[f32],
    out: &mut [f32],
    n_heads: u32,
    head_dim: u32,
    #[comptime] words_per_lane: u32,
    #[comptime] split_kv: u32,
    #[comptime] use_exp2: bool,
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

    let mut m_global = f32::new(-1.0e30);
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
        let w_raw = if comptime!(use_exp2) {
            f32::exp2(ms - m_global)
        } else {
            f32::exp(ms - m_global)
        };
        let w_s = select(ls > 0.0f32, w_raw, 0.0f32);
        l_global += w_s * ls;
        let vw = Vector::new(w_s);
        o0 = fma(vw, load_sh_vec4(split_buf, slot_base + d0), o0);
        if words_per_lane >= 2u32 {
            o1 = fma(vw, load_sh_vec4(split_buf, slot_base + d1), o1);
        }
        if words_per_lane == 4u32 {
            o2 = fma(vw, load_sh_vec4(split_buf, slot_base + d2), o2);
            o3 = fma(vw, load_sh_vec4(split_buf, slot_base + d3), o3);
        }
    }

    let inv_l = Vector::new(select(l_global > 0.0f32, 1.0f32 / l_global, 0.0f32));
    let out_base = bh * hd;
    write_out_vec4(out, out_base + d0, o0 * inv_l);
    if words_per_lane >= 2u32 {
        write_out_vec4(out, out_base + d1, o1 * inv_l);
    }
    if words_per_lane == 4u32 {
        write_out_vec4(out, out_base + d2, o2 * inv_l);
        write_out_vec4(out, out_base + d3, o3 * inv_l);
    }
}

/// Pass 2 of Split-KV FlashDecoding (base-`e`, preserved for `mla`/`csa2`/`relpos`/`sparse_attn`).
#[cube(launch_unchecked)]
pub(crate) fn flash_attention_split_reduce_kernel(
    split_buf: &[f32],
    out: &mut [f32],
    n_heads: u32,
    head_dim: u32,
    #[comptime] words_per_lane: u32,
    #[comptime] split_kv: u32,
) {
    split_reduce_impl(
        split_buf,
        out,
        n_heads,
        head_dim,
        words_per_lane,
        split_kv,
        false,
    );
}

/// Pass 2 of Split-KV FlashDecoding (base-`2`, paired with `log2`-domain pass 1 kernels).
#[cube(launch_unchecked)]
pub(crate) fn flash_attention_split_reduce_exp2_kernel(
    split_buf: &[f32],
    out: &mut [f32],
    n_heads: u32,
    head_dim: u32,
    #[comptime] words_per_lane: u32,
    #[comptime] split_kv: u32,
) {
    split_reduce_impl(
        split_buf,
        out,
        n_heads,
        head_dim,
        words_per_lane,
        split_kv,
        true,
    );
}

/// 4-head GQA Split-KV Flash-Decoding (`words_per_lane <= 4`) in `log2` domain with guarded
/// rescaling, optional Wave16 WG packing, and optional native `dp4a` Q8 KV scoring.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
pub(crate) fn flash_attention_split_kv_gqa4_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    positions: &[u32],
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
    #[comptime] kv_q8_dp4a: bool,
    #[comptime] pack_splits: bool,
    #[comptime] indirect_pos: bool,
    #[comptime] words_per_lane: u32,
    #[comptime] split_kv: u32,
) {
    let n_splits = split_kv as usize;
    let h0 = (CUBE_POS_X as usize) * 4usize;
    let h1 = h0 + 1usize;
    let h2 = h0 + 2usize;
    let h3 = h0 + 3usize;
    let split_id = if comptime!(pack_splits) {
        (CUBE_POS_Y as usize) * 4usize + (PLANE_POS as usize)
    } else {
        CUBE_POS_Y as usize
    };
    let lane = if comptime!(pack_splits) {
        UNIT_POS_PLANE as usize
    } else {
        UNIT_POS_X as usize
    };
    let pd = if comptime!(pack_splits) {
        PLANE_DIM as usize
    } else {
        CUBE_DIM_X as usize
    };
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h0 / (nh / nkv);
    let pos_eff = if comptime!(indirect_pos) {
        positions[0usize]
    } else {
        pos_start
    };
    let kv_len = (pos_eff as usize) + 1usize;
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
    let scale_log2 = scale * LOG2_E;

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

    let mut qq0_0 = 0u32;
    let mut qs0_0 = 0.0f32;
    let mut qq1_0 = 0u32;
    let mut qs1_0 = 0.0f32;
    let mut qq2_0 = 0u32;
    let mut qs2_0 = 0.0f32;
    let mut qq3_0 = 0u32;
    let mut qs3_0 = 0.0f32;
    let mut qq0_1 = 0u32;
    let mut qs0_1 = 0.0f32;
    let mut qq1_1 = 0u32;
    let mut qs1_1 = 0.0f32;
    let mut qq2_1 = 0u32;
    let mut qs2_1 = 0.0f32;
    let mut qq3_1 = 0u32;
    let mut qs3_1 = 0.0f32;
    let mut qq0_2 = 0u32;
    let mut qs0_2 = 0.0f32;
    let mut qq1_2 = 0u32;
    let mut qs1_2 = 0.0f32;
    let mut qq2_2 = 0u32;
    let mut qs2_2 = 0.0f32;
    let mut qq3_2 = 0u32;
    let mut qs3_2 = 0.0f32;
    let mut qq0_3 = 0u32;
    let mut qs0_3 = 0.0f32;
    let mut qq1_3 = 0u32;
    let mut qs1_3 = 0.0f32;
    let mut qq2_3 = 0u32;
    let mut qs2_3 = 0.0f32;
    let mut qq3_3 = 0u32;
    let mut qs3_3 = 0.0f32;
    if comptime!(kv_q8_dp4a) {
        let (p0, s0) = quantize_q8_subblock_lane(q0_0);
        let (p1, s1) = quantize_q8_subblock_lane(q1_0);
        let (p2, s2) = quantize_q8_subblock_lane(q2_0);
        let (p3, s3) = quantize_q8_subblock_lane(q3_0);
        qq0_0 = p0;
        qs0_0 = s0;
        qq1_0 = p1;
        qs1_0 = s1;
        qq2_0 = p2;
        qs2_0 = s2;
        qq3_0 = p3;
        qs3_0 = s3;
        if words_per_lane >= 2u32 {
            let (p0, s0) = quantize_q8_subblock_lane(q0_1);
            let (p1, s1) = quantize_q8_subblock_lane(q1_1);
            let (p2, s2) = quantize_q8_subblock_lane(q2_1);
            let (p3, s3) = quantize_q8_subblock_lane(q3_1);
            qq0_1 = p0;
            qs0_1 = s0;
            qq1_1 = p1;
            qs1_1 = s1;
            qq2_1 = p2;
            qs2_1 = s2;
            qq3_1 = p3;
            qs3_1 = s3;
        }
        if words_per_lane == 4u32 {
            let (p0, s0) = quantize_q8_subblock_lane(q0_2);
            let (p1, s1) = quantize_q8_subblock_lane(q1_2);
            let (p2, s2) = quantize_q8_subblock_lane(q2_2);
            let (p3, s3) = quantize_q8_subblock_lane(q3_2);
            qq0_2 = p0;
            qs0_2 = s0;
            qq1_2 = p1;
            qs1_2 = s1;
            qq2_2 = p2;
            qs2_2 = s2;
            qq3_2 = p3;
            qs3_2 = s3;
            let (p0, s0) = quantize_q8_subblock_lane(q0_3);
            let (p1, s1) = quantize_q8_subblock_lane(q1_3);
            let (p2, s2) = quantize_q8_subblock_lane(q2_3);
            let (p3, s3) = quantize_q8_subblock_lane(q3_3);
            qq0_3 = p0;
            qs0_3 = s0;
            qq1_3 = p1;
            qs1_3 = s1;
            qq2_3 = p2;
            qs2_3 = s2;
            qq3_3 = p3;
            qs3_3 = s3;
        }
    }

    let mut m0 = f32::new(-1.0e30);
    let mut l0 = f32::new(0.0);
    let mut m1 = f32::new(-1.0e30);
    let mut l1 = f32::new(0.0);
    let mut m2 = f32::new(-1.0e30);
    let mut l2 = f32::new(0.0);
    let mut m3 = f32::new(-1.0e30);
    let mut l3 = f32::new(0.0);
    if has_sinks && split_id == 0usize {
        m0 = sinks[h0] * LOG2_E;
        l0 = f32::new(1.0);
        m1 = sinks[h1] * LOG2_E;
        l1 = f32::new(1.0);
        m2 = sinks[h2] * LOG2_E;
        l2 = f32::new(1.0);
        m3 = sinks[h3] * LOG2_E;
        l3 = f32::new(1.0);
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
                let mut dot0: f32;
                let mut dot1: f32;
                let mut dot2: f32;
                let mut dot3: f32;
                if comptime!(kv_q8_dp4a) {
                    let sc0 = unpack_f16_lo(k_cache[row_base + q8_off0]);
                    let kw0 = i32::reinterpret(k_cache[row_base + q8_off0 + 1usize + in_sub_w0]);
                    dot0 = f32::cast_from(dp4a(kw0, i32::reinterpret(qq0_0), 0i32)) * (sc0 * qs0_0);
                    dot1 = f32::cast_from(dp4a(kw0, i32::reinterpret(qq1_0), 0i32)) * (sc0 * qs1_0);
                    dot2 = f32::cast_from(dp4a(kw0, i32::reinterpret(qq2_0), 0i32)) * (sc0 * qs2_0);
                    dot3 = f32::cast_from(dp4a(kw0, i32::reinterpret(qq3_0), 0i32)) * (sc0 * qs3_0);
                    if words_per_lane >= 2u32 {
                        let sc1 = unpack_f16_lo(k_cache[row_base + q8_off1]);
                        let kw1 =
                            i32::reinterpret(k_cache[row_base + q8_off1 + 1usize + in_sub_w1]);
                        dot0 += f32::cast_from(dp4a(kw1, i32::reinterpret(qq0_1), 0i32))
                            * (sc1 * qs0_1);
                        dot1 += f32::cast_from(dp4a(kw1, i32::reinterpret(qq1_1), 0i32))
                            * (sc1 * qs1_1);
                        dot2 += f32::cast_from(dp4a(kw1, i32::reinterpret(qq2_1), 0i32))
                            * (sc1 * qs2_1);
                        dot3 += f32::cast_from(dp4a(kw1, i32::reinterpret(qq3_1), 0i32))
                            * (sc1 * qs3_1);
                    }
                    if words_per_lane == 4u32 {
                        let sc2 = unpack_f16_lo(k_cache[row_base + q8_off2]);
                        let kw2 =
                            i32::reinterpret(k_cache[row_base + q8_off2 + 1usize + in_sub_w2]);
                        let sc3 = unpack_f16_lo(k_cache[row_base + q8_off3]);
                        let kw3 =
                            i32::reinterpret(k_cache[row_base + q8_off3 + 1usize + in_sub_w3]);
                        dot0 += f32::cast_from(dp4a(kw2, i32::reinterpret(qq0_2), 0i32))
                            * (sc2 * qs0_2)
                            + f32::cast_from(dp4a(kw3, i32::reinterpret(qq0_3), 0i32))
                                * (sc3 * qs0_3);
                        dot1 += f32::cast_from(dp4a(kw2, i32::reinterpret(qq1_2), 0i32))
                            * (sc2 * qs1_2)
                            + f32::cast_from(dp4a(kw3, i32::reinterpret(qq1_3), 0i32))
                                * (sc3 * qs1_3);
                        dot2 += f32::cast_from(dp4a(kw2, i32::reinterpret(qq2_2), 0i32))
                            * (sc2 * qs2_2)
                            + f32::cast_from(dp4a(kw3, i32::reinterpret(qq2_3), 0i32))
                                * (sc3 * qs2_3);
                        dot3 += f32::cast_from(dp4a(kw2, i32::reinterpret(qq3_2), 0i32))
                            * (sc2 * qs3_2)
                            + f32::cast_from(dp4a(kw3, i32::reinterpret(qq3_3), 0i32))
                                * (sc3 * qs3_3);
                    }
                } else {
                    let k0 = read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
                    dot0 = vec4_dot(q0_0, k0);
                    dot1 = vec4_dot(q1_0, k0);
                    dot2 = vec4_dot(q2_0, k0);
                    dot3 = vec4_dot(q3_0, k0);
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
                }

                let sc0 = plane_sum(dot0) * scale_log2;
                let sc1 = plane_sum(dot1) * scale_log2;
                let sc2 = plane_sum(dot2) * scale_log2;
                let sc3 = plane_sum(dot3) * scale_log2;

                let m_new0 = f32::max(m0, sc0);
                let al0 = f32::exp2(m0 - m_new0);
                let p0 = f32::exp2(sc0 - m_new0);
                let va0 = Vector::new(al0);
                let vp0 = Vector::new(p0);

                let m_new1 = f32::max(m1, sc1);
                let al1 = f32::exp2(m1 - m_new1);
                let p1 = f32::exp2(sc1 - m_new1);
                let va1 = Vector::new(al1);
                let vp1 = Vector::new(p1);

                let m_new2 = f32::max(m2, sc2);
                let al2 = f32::exp2(m2 - m_new2);
                let p2 = f32::exp2(sc2 - m_new2);
                let va2 = Vector::new(al2);
                let vp2 = Vector::new(p2);

                let m_new3 = f32::max(m3, sc3);
                let al3 = f32::exp2(m3 - m_new3);
                let p3 = f32::exp2(sc3 - m_new3);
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
                m0 = m_new0;
                l1 = l1 * al1 + p1;
                m1 = m_new1;
                l2 = l2 * al2 + p2;
                m2 = m_new2;
                l3 = l3 * al3 + p3;
                m3 = m_new3;
                row_base += slot_step;
            }
            blk_idx += 1usize;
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

/// Pass 1 of Split-KV FlashDecoding (`batch == 1`) pairing 2 GQA heads sharing one `kv_h`
/// in `log2` domain with guarded rescaling, optional Wave16 WG packing, and optional `dp4a`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn flash_attention_split_kv_pair_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    positions: &[u32],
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
    #[comptime] kv_q8_dp4a: bool,
    #[comptime] pack_splits: bool,
    #[comptime] indirect_pos: bool,
    #[comptime] words_per_lane: u32,
    #[comptime] split_kv: u32,
) {
    let split_kv_u = comptime!(split_kv as usize);
    let h0 = (CUBE_POS_X as usize) * 2usize;
    let h1 = h0 + 1usize;
    let split_id = if comptime!(pack_splits) {
        (CUBE_POS_Y as usize) * 4usize + (PLANE_POS as usize)
    } else {
        CUBE_POS_Y as usize
    };
    let lane = if comptime!(pack_splits) {
        UNIT_POS_PLANE as usize
    } else {
        UNIT_POS_X as usize
    };
    let pd = if comptime!(pack_splits) {
        PLANE_DIM as usize
    } else {
        CUBE_DIM_X as usize
    };
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h0 / (nh / nkv);
    let pos_eff = if comptime!(indirect_pos) {
        positions[0usize]
    } else {
        pos_start
    };
    let kv_len = (pos_eff as usize) + 1usize;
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
    let scale_log2 = scale * LOG2_E;

    let qa_base = h0 * hd;
    let qb_base = h1 * hd;
    let d0 = lane * 4usize;
    let qva0 = load_sh_vec4(q, qa_base + d0);
    let qvb0 = load_sh_vec4(q, qb_base + d0);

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
        qva1 = load_sh_vec4(q, qa_base + d1);
        qvb1 = load_sh_vec4(q, qb_base + d1);
    }
    if words_per_lane == 4u32 {
        qva2 = load_sh_vec4(q, qa_base + d2);
        qvb2 = load_sh_vec4(q, qb_base + d2);
        qva3 = load_sh_vec4(q, qa_base + d3);
        qvb3 = load_sh_vec4(q, qb_base + d3);
    }

    let mut qqa0 = 0u32;
    let mut qsa0 = 0.0f32;
    let mut qqb0 = 0u32;
    let mut qsb0 = 0.0f32;
    let mut qqa1 = 0u32;
    let mut qsa1 = 0.0f32;
    let mut qqb1 = 0u32;
    let mut qsb1 = 0.0f32;
    let mut qqa2 = 0u32;
    let mut qsa2 = 0.0f32;
    let mut qqb2 = 0u32;
    let mut qsb2 = 0.0f32;
    let mut qqa3 = 0u32;
    let mut qsa3 = 0.0f32;
    let mut qqb3 = 0u32;
    let mut qsb3 = 0.0f32;
    if comptime!(kv_q8_dp4a) {
        let (pa0, sa0) = quantize_q8_subblock_lane(qva0);
        let (pb0, sb0) = quantize_q8_subblock_lane(qvb0);
        qqa0 = pa0;
        qsa0 = sa0;
        qqb0 = pb0;
        qsb0 = sb0;
        if words_per_lane >= 2u32 {
            let (pa1, sa1) = quantize_q8_subblock_lane(qva1);
            let (pb1, sb1) = quantize_q8_subblock_lane(qvb1);
            qqa1 = pa1;
            qsa1 = sa1;
            qqb1 = pb1;
            qsb1 = sb1;
        }
        if words_per_lane == 4u32 {
            let (pa2, sa2) = quantize_q8_subblock_lane(qva2);
            let (pb2, sb2) = quantize_q8_subblock_lane(qvb2);
            let (pa3, sa3) = quantize_q8_subblock_lane(qva3);
            let (pb3, sb3) = quantize_q8_subblock_lane(qvb3);
            qqa2 = pa2;
            qsa2 = sa2;
            qqb2 = pb2;
            qsb2 = sb2;
            qqa3 = pa3;
            qsa3 = sa3;
            qqb3 = pb3;
            qsb3 = sb3;
        }
    }

    let mut ma = f32::new(-1.0e30);
    let mut la = f32::new(0.0);
    let mut mb = f32::new(-1.0e30);
    let mut lb = f32::new(0.0);
    if has_sinks && split_id == 0usize {
        ma = sinks[h0] * LOG2_E;
        la = f32::new(1.0);
        mb = sinks[h1] * LOG2_E;
        lb = f32::new(1.0);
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
                let mut dot_a: f32;
                let mut dot_b: f32;
                if comptime!(kv_q8_dp4a) {
                    let sc0 = unpack_f16_lo(k_cache[row_base + q8_off0]);
                    let kw0 = i32::reinterpret(k_cache[row_base + q8_off0 + 1usize + in_sub_w0]);
                    dot_a = f32::cast_from(dp4a(kw0, i32::reinterpret(qqa0), 0i32)) * (sc0 * qsa0);
                    dot_b = f32::cast_from(dp4a(kw0, i32::reinterpret(qqb0), 0i32)) * (sc0 * qsb0);
                    if words_per_lane >= 2u32 {
                        let sc1 = unpack_f16_lo(k_cache[row_base + q8_off1]);
                        let kw1 =
                            i32::reinterpret(k_cache[row_base + q8_off1 + 1usize + in_sub_w1]);
                        dot_a +=
                            f32::cast_from(dp4a(kw1, i32::reinterpret(qqa1), 0i32)) * (sc1 * qsa1);
                        dot_b +=
                            f32::cast_from(dp4a(kw1, i32::reinterpret(qqb1), 0i32)) * (sc1 * qsb1);
                    }
                    if words_per_lane == 4u32 {
                        let sc2 = unpack_f16_lo(k_cache[row_base + q8_off2]);
                        let kw2 =
                            i32::reinterpret(k_cache[row_base + q8_off2 + 1usize + in_sub_w2]);
                        let sc3 = unpack_f16_lo(k_cache[row_base + q8_off3]);
                        let kw3 =
                            i32::reinterpret(k_cache[row_base + q8_off3 + 1usize + in_sub_w3]);
                        dot_a += f32::cast_from(dp4a(kw2, i32::reinterpret(qqa2), 0i32))
                            * (sc2 * qsa2)
                            + f32::cast_from(dp4a(kw3, i32::reinterpret(qqa3), 0i32))
                                * (sc3 * qsa3);
                        dot_b += f32::cast_from(dp4a(kw2, i32::reinterpret(qqb2), 0i32))
                            * (sc2 * qsb2)
                            + f32::cast_from(dp4a(kw3, i32::reinterpret(qqb3), 0i32))
                                * (sc3 * qsb3);
                    }
                } else {
                    let k0 = read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
                    dot_a = vec4_dot(qva0, k0);
                    dot_b = vec4_dot(qvb0, k0);
                    if words_per_lane >= 2u32 {
                        let k1 = read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
                        dot_a += vec4_dot(qva1, k1);
                        dot_b += vec4_dot(qvb1, k1);
                    }
                    if words_per_lane == 4u32 {
                        let k2 = read_kv_vec4(k_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8);
                        let k3 = read_kv_vec4(k_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8);
                        dot_a += vec4_dot(qva2, k2) + vec4_dot(qva3, k3);
                        dot_b += vec4_dot(qvb2, k2) + vec4_dot(qvb3, k3);
                    }
                }

                let score_a = plane_sum(dot_a) * scale_log2;
                let score_b = plane_sum(dot_b) * scale_log2;

                let m_new_a = f32::max(ma, score_a);
                let aa = f32::exp2(ma - m_new_a);
                let pa = f32::exp2(score_a - m_new_a);
                let vaa = Vector::new(aa);
                let vpa = Vector::new(pa);

                let m_new_b = f32::max(mb, score_b);
                let ab = f32::exp2(mb - m_new_b);
                let pb = f32::exp2(score_b - m_new_b);
                let vab = Vector::new(ab);
                let vpb = Vector::new(pb);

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
                la = la * aa + pa;
                ma = m_new_a;
                lb = lb * ab + pb;
                mb = m_new_b;
                row_base += slot_step;
            }
            blk_idx += 1usize;
        }
    }

    let split_stride = hd + 2usize;
    let slot_a = (h0 * split_kv_u + split_id) * split_stride;
    let slot_b = (h1 * split_kv_u + split_id) * split_stride;
    store_sh_vec4(split_buf, slot_a + d0, acca0);
    store_sh_vec4(split_buf, slot_b + d0, accb0);
    if words_per_lane >= 2u32 {
        store_sh_vec4(split_buf, slot_a + d1, acca1);
        store_sh_vec4(split_buf, slot_b + d1, accb1);
    }
    if words_per_lane == 4u32 {
        store_sh_vec4(split_buf, slot_a + d2, acca2);
        store_sh_vec4(split_buf, slot_b + d2, accb2);
        store_sh_vec4(split_buf, slot_a + d3, acca3);
        store_sh_vec4(split_buf, slot_b + d3, accb3);
    }
    if lane == 0usize {
        split_buf[slot_a + hd] = ma;
        split_buf[slot_a + hd + 1usize] = la;
        split_buf[slot_b + hd] = mb;
        split_buf[slot_b + hd + 1usize] = lb;
    }
}

#[cube]
fn split_reduce_q8_1_impl(
    split_buf: &[f32],
    out_qs: &mut [u32],
    out_scales: &mut [f32],
    head_dim: u32,
    #[comptime] words_per_lane: u32,
    #[comptime] split_kv: u32,
    #[comptime] use_exp2: bool,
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

    let mut m_global = f32::new(-1.0e30);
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
        let w_raw = if comptime!(use_exp2) {
            f32::exp2(ms - m_global)
        } else {
            f32::exp(ms - m_global)
        };
        let w_s = select(ls > 0.0f32, w_raw, 0.0f32);
        l_global += w_s * ls;
        let vw = Vector::new(w_s);
        o0 = fma(vw, load_sh_vec4(split_buf, slot_base + d0), o0);
        if words_per_lane >= 2u32 {
            o1 = fma(vw, load_sh_vec4(split_buf, slot_base + d1), o1);
        }
        if words_per_lane == 4u32 {
            o2 = fma(vw, load_sh_vec4(split_buf, slot_base + d2), o2);
            o3 = fma(vw, load_sh_vec4(split_buf, slot_base + d3), o3);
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

/// Pass 2 of Split-KV FlashDecoding emitting `Q8_1` (base-`2`).
#[cube(launch_unchecked)]
pub(crate) fn flash_attention_split_reduce_q8_1_exp2_kernel(
    split_buf: &[f32],
    out_qs: &mut [u32],
    out_scales: &mut [f32],
    head_dim: u32,
    #[comptime] words_per_lane: u32,
    #[comptime] split_kv: u32,
) {
    split_reduce_q8_1_impl(
        split_buf,
        out_qs,
        out_scales,
        head_dim,
        words_per_lane,
        split_kv,
        true,
    );
}

/// Pass 1 of Split-KV FlashDecoding for narrow head dims (`head_dim == plane_dim` or `2 * plane_dim`)
/// in `log2` domain with guarded rescaling.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn flash_attention_split_kv_narrow_kernel(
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
    let scale_log2 = scale * LOG2_E;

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
        f32::new(0.0)
    };

    let mut m_i = f32::new(-1.0e30);
    let mut l_i = f32::new(0.0);
    if has_sinks && split_id == 0usize {
        m_i = sinks[h] * LOG2_E;
        l_i = f32::new(1.0);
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

                let score = plane_sum(local_dot) * scale_log2;
                let m_new = f32::max(m_i, score);
                let alpha = f32::exp2(m_i - m_new);
                let p = f32::exp2(score - m_new);
                if elems_per_lane == 2u32 {
                    let vp = read_kv_pair(v_cache, row_base, d0, q8_off0, in_sub_w0, shift0, kv_q8);
                    acc0 = fma(p, vp.extract(0usize), acc0 * alpha);
                    acc1 = fma(p, vp.extract(1usize), acc1 * alpha);
                } else {
                    acc0 = fma(p, read_kv_elem(v_cache, row_base, d0, kv_q8), acc0 * alpha);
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
/// sharing each K/V row fetch across 4 GQA query heads in `log2` domain with guarded rescaling.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn flash_attention_split_kv_gqa4_w64_kernel(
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
    let scale_log2 = scale * LOG2_E;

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

    let mut m0 = f32::new(-1.0e30);
    let mut l0 = f32::new(0.0);
    let mut m1 = f32::new(-1.0e30);
    let mut l1 = f32::new(0.0);
    let mut m2 = f32::new(-1.0e30);
    let mut l2 = f32::new(0.0);
    let mut m3 = f32::new(-1.0e30);
    let mut l3 = f32::new(0.0);
    if has_sinks && split_id == 0usize {
        m0 = sinks[h0] * LOG2_E;
        l0 = f32::new(1.0);
        m1 = sinks[h1] * LOG2_E;
        l1 = f32::new(1.0);
        m2 = sinks[h2] * LOG2_E;
        l2 = f32::new(1.0);
        m3 = sinks[h3] * LOG2_E;
        l3 = f32::new(1.0);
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

                let sc0 = plane_sum(q0a * ka + q0b * kb) * scale_log2;
                let sc1 = plane_sum(q1a * ka + q1b * kb) * scale_log2;
                let sc2 = plane_sum(q2a * ka + q2b * kb) * scale_log2;
                let sc3 = plane_sum(q3a * ka + q3b * kb) * scale_log2;

                let m_new0 = f32::max(m0, sc0);
                let al0 = f32::exp2(m0 - m_new0);
                let p0 = f32::exp2(sc0 - m_new0);

                let m_new1 = f32::max(m1, sc1);
                let al1 = f32::exp2(m1 - m_new1);
                let p1 = f32::exp2(sc1 - m_new1);

                let m_new2 = f32::max(m2, sc2);
                let al2 = f32::exp2(m2 - m_new2);
                let p2 = f32::exp2(sc2 - m_new2);

                let m_new3 = f32::max(m3, sc3);
                let al3 = f32::exp2(m3 - m_new3);
                let p3 = f32::exp2(sc3 - m_new3);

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
                m0 = m_new0;
                l1 = l1 * al1 + p1;
                m1 = m_new1;
                l2 = l2 * al2 + p2;
                m2 = m_new2;
                l3 = l3 * al3 + p3;
                m3 = m_new3;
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

#[cube]
fn split_reduce_narrow_impl(
    split_buf: &[f32],
    out: &mut [f32],
    head_dim: u32,
    #[comptime] elems_per_lane: u32,
    #[comptime] split_kv: u32,
    #[comptime] use_exp2: bool,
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

    let mut m_global = f32::new(-1.0e30);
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
        let w_raw = if comptime!(use_exp2) {
            f32::exp2(ms - m_global)
        } else {
            f32::exp(ms - m_global)
        };
        let w_s = select(ls > 0.0f32, w_raw, 0.0f32);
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

/// Pass 2 of Split-KV FlashDecoding for narrow head dims (base-`e`, preserved for `relpos`).
#[cube(launch_unchecked)]
pub(crate) fn flash_attention_split_reduce_narrow_kernel(
    split_buf: &[f32],
    out: &mut [f32],
    head_dim: u32,
    #[comptime] elems_per_lane: u32,
    #[comptime] split_kv: u32,
) {
    split_reduce_narrow_impl(split_buf, out, head_dim, elems_per_lane, split_kv, false);
}

/// Pass 2 of Split-KV FlashDecoding for narrow head dims (base-`2`).
#[cube(launch_unchecked)]
pub(crate) fn flash_attention_split_reduce_narrow_exp2_kernel(
    split_buf: &[f32],
    out: &mut [f32],
    head_dim: u32,
    #[comptime] elems_per_lane: u32,
    #[comptime] split_kv: u32,
) {
    split_reduce_narrow_impl(split_buf, out, head_dim, elems_per_lane, split_kv, true);
}

pub(crate) fn choose_split_kv(
    kv_span: usize,
    n_heads: usize,
    head_dim: usize,
    split_buf: Option<&GpuBuffer>,
) -> Option<(&GpuBuffer, u32)> {
    if kv_span < SPLIT_KV_MIN_KV_SPAN {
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
pub(crate) fn launch_split_kv_pass1(
    dev: &Device,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    positions: Option<&GpuBuffer>,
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
    let indirect_pos = positions.is_some();
    let pos_buf = positions.unwrap_or(block_table);
    let kv_q8_dp4a = kv_q8 && dev.supports_native_dp4a;
    // Pack 4 planes into one WG for compact DP4A Q8 queries (Wave16 -> 64, Wave32 -> 128).
    // On 40-CU ROCm HIP (gfx1151), packing shrinks small-head grids (e.g. 4x2=8 WGs at KV=512).
    let pack_splits = kv_q8_dp4a
        && dev.profile.backend_name != "rocm-hip"
        && (dev.has_fixed_plane_dim(16) || dev.has_fixed_plane_dim(32))
        && split_kv.is_multiple_of(4);
    let cube_dim = if pack_splits {
        CubeDim::new_1d(dev.plane_size_min * 4)
    } else {
        CubeDim::new_1d(dev.plane_size_min)
    };
    let grid_y = if pack_splits { split_kv / 4 } else { split_kv };

    if n_heads.is_multiple_of(n_kv_heads)
        && (n_heads / n_kv_heads).is_multiple_of(4)
        && words_per_lane <= 4
    {
        unsafe {
            flash_attention_split_kv_gqa4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static((n_heads / 4) as u32, grid_y, 1),
                cube_dim,
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                pos_buf.as_arg(),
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
                kv_q8_dp4a,
                pack_splits,
                indirect_pos,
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
                CubeCount::Static((n_heads / 2) as u32, grid_y, 1),
                cube_dim,
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                pos_buf.as_arg(),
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
                kv_q8_dp4a,
                pack_splits,
                indirect_pos,
                words_per_lane,
                split_kv,
            );
        }
    } else {
        unsafe {
            flash_attention_split_kv_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_heads as u32, grid_y, 1),
                cube_dim,
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                pos_buf.as_arg(),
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
                kv_q8_dp4a,
                pack_splits,
                indirect_pos,
                words_per_lane,
                split_kv,
            );
        }
    }
    dev.record_launch();
}

/// Pass 1 of batched Split-KV FlashDecoding (`batch >= 2`) in `log2` domain.
/// `CUBE_POS_X = h`, `CUBE_POS_Y = split_id`, `CUBE_POS_Z = b`.
/// Pairs with [`flash_attention_split_reduce_exp2_kernel`] launched with `(n_heads, batch, 1)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn flash_attention_split_kv_batched_kernel(
    q: &[f32],
    block_table: &[u32],
    seq_lens: &[u32],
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
    bt_stride: u32,
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] words_per_lane: u32,
    #[comptime] split_kv: u32,
    #[comptime] batched_seqs: bool,
) {
    let split_kv_u = comptime!(split_kv as usize);
    let h = CUBE_POS_X as usize;
    let split_id = CUBE_POS_Y as usize;
    let b = CUBE_POS_Z as usize;
    let lane = UNIT_POS_X as usize;
    let pd = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let bh = b * nh + h;
    let kv_len = if comptime!(batched_seqs) {
        seq_lens[b] as usize
    } else {
        (pos_start as usize) + b + 1usize
    };
    let bt_base = if comptime!(batched_seqs) {
        b * (bt_stride as usize)
    } else {
        usize::new(0i64)
    };
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };
    let total_len = select(kv_len > t_start, kv_len - t_start, 0usize);
    let chunk = total_len.div_ceil(split_kv_u);
    let s_start = t_start + split_id * chunk;
    let s_end_raw = s_start + chunk;
    let s_end = select(s_end_raw < kv_len, s_end_raw, kv_len);
    let scale_log2 = scale * LOG2_E;

    let mut m_i = f32::new(-1.0e30);
    let mut l_i = f32::new(0.0);
    if has_sinks && split_id == 0usize {
        m_i = sinks[h] * LOG2_E;
        l_i = f32::new(1.0);
    }

    let d0 = lane * 4usize;
    let d1 = (lane + pd) * 4usize;
    let d2 = (lane + pd * 2usize) * 4usize;
    let d3 = (lane + pd * 3usize) * 4usize;
    let mut acc0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc3 = Vector::<f32, Const<4>>::new(0.0f32);

    if s_start < s_end {
        let q_base = bh * hd;
        let qv0 = load_sh_vec4(q, q_base + d0);
        let mut qv1 = Vector::<f32, Const<4>>::new(0.0f32);
        if words_per_lane >= 2u32 {
            qv1 = load_sh_vec4(q, q_base + d1);
        }
        let mut qv2 = Vector::<f32, Const<4>>::new(0.0f32);
        let mut qv3 = Vector::<f32, Const<4>>::new(0.0f32);
        if words_per_lane == 4u32 {
            qv2 = load_sh_vec4(q, q_base + d2);
            qv3 = load_sh_vec4(q, q_base + d3);
        }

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

        let bs = block_size as usize;
        let r_stride = row_stride_u32 as usize;
        let slot_step = nkv * r_stride;
        let first_blk = s_start / bs;
        let last_blk = (s_end - 1usize) / bs;
        let mut blk_idx = first_blk;
        while blk_idx <= last_blk {
            let phys_blk = block_table[bt_base + blk_idx] as usize;
            let slot_lo = select(blk_idx == first_blk, s_start % bs, 0usize);
            let slot_hi = select(blk_idx == last_blk, ((s_end - 1usize) % bs) + 1usize, bs);
            let mut row_base = ((phys_blk * bs + slot_lo) * nkv + kv_h) * r_stride;
            for _slot in slot_lo..slot_hi {
                let mut local_dot = vec4_dot(
                    qv0,
                    read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8),
                );
                if words_per_lane >= 2u32 {
                    local_dot += vec4_dot(
                        qv1,
                        read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8),
                    );
                }
                if words_per_lane == 4u32 {
                    local_dot += vec4_dot(
                        qv2,
                        read_kv_vec4(k_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8),
                    ) + vec4_dot(
                        qv3,
                        read_kv_vec4(k_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8),
                    );
                }
                let score = plane_sum(local_dot) * scale_log2;
                let m_new = f32::max(m_i, score);
                let alpha = f32::exp2(m_i - m_new);
                let p = f32::exp2(score - m_new);
                let va = Vector::new(alpha);
                let vp = Vector::new(p);
                let v0 = read_kv_vec4(v_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
                acc0 = fma(vp, v0, acc0 * va);
                if words_per_lane >= 2u32 {
                    let v1 = read_kv_vec4(v_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
                    acc1 = fma(vp, v1, acc1 * va);
                }
                if words_per_lane == 4u32 {
                    let v2 = read_kv_vec4(v_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8);
                    let v3 = read_kv_vec4(v_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8);
                    acc2 = fma(vp, v2, acc2 * va);
                    acc3 = fma(vp, v3, acc3 * va);
                }
                l_i = l_i * alpha + p;
                m_i = m_new;
                row_base += slot_step;
            }
            blk_idx += 1usize;
        }
    }

    let split_stride = hd + 2usize;
    let slot_base = (bh * split_kv_u + split_id) * split_stride;
    store_sh_vec4(split_buf, slot_base + d0, acc0);
    if words_per_lane >= 2u32 {
        store_sh_vec4(split_buf, slot_base + d1, acc1);
    }
    if words_per_lane == 4u32 {
        store_sh_vec4(split_buf, slot_base + d2, acc2);
        store_sh_vec4(split_buf, slot_base + d3, acc3);
    }
    if lane == 0usize {
        split_buf[slot_base + hd] = m_i;
        split_buf[slot_base + hd + 1usize] = l_i;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_split_kv_batched(
    dev: &Device,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    seq_lens: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    sinks_buf: &GpuBuffer,
    out: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    bt_stride: usize,
    cfg: AttnConfig<'_>,
    has_sinks: bool,
    kv_q8: bool,
    words_per_lane: u32,
    split_kv: u32,
    batched_seqs: bool,
) {
    let sb = dev.empty_f32(batch * n_heads * (split_kv as usize) * (head_dim + 2));
    unsafe {
        flash_attention_split_kv_batched_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_heads as u32, split_kv, batch as u32),
            CubeDim::new_1d(dev.plane_size_min),
            q.as_arg(),
            block_table.as_arg(),
            seq_lens.as_arg(),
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
            bt_stride as u32,
            cfg.window_size as u32,
            cfg.scale,
            has_sinks,
            kv_q8,
            words_per_lane,
            split_kv,
            batched_seqs,
        );
    }
    dev.record_launch();
    unsafe {
        flash_attention_split_reduce_exp2_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_heads as u32, batch as u32, 1),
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
}
