use super::*;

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
pub(super) fn split_reduce_q8_1_impl(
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
