use super::*;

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
pub(super) fn split_reduce_narrow_impl(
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
