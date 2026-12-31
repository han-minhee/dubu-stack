use super::super::*;
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::unpack_f16_lo;

const LOG2_E: f32 = core::f32::consts::LOG2_E;

/// Minimum effective KV span at which batch-1 decode attention switches to
/// split-KV (see [`choose_split_kv`]). Batched verify attention stays single-pass,
/// so speculative verification near or past this span can diverge numerically.
pub(crate) const SPLIT_KV_MIN_KV_SPAN: usize = 64;

mod gqa4;
mod launch;
mod narrow;
mod pair;

pub(crate) use gqa4::*;
pub(crate) use launch::*;
pub(crate) use narrow::*;
pub(crate) use pair::*;

/// Quantize one lane's 4 `f32` query elements into packed signed `i8x4` plus the shared
/// 32-element subblock scale (each 8 consecutive lanes form one `Q8_0`-compatible subblock).
#[cube]
pub(super) fn quantize_q8_subblock_lane(v: Vector<f32, Const<4>>) -> (u32, f32) {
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
pub(super) fn split_reduce_impl(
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
