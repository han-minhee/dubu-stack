use super::*;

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
