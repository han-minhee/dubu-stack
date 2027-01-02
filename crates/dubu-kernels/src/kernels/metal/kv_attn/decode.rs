use super::*;

/// Register-only (`0 B` threadgroup memory), GQA-grouped Wave32 Split-K / direct Flash-Decoding
/// kernel for Hadamard-rotated KV caches (`KV_Q4_H`, `K4V3`, `K4V2`) covering
/// `head_dim in {128, 256, 512}` (`n_blk in {4, 8, 16}`).
///
/// Key Apple Silicon optimizations:
/// - **Packed splits (`pack_splits in {1, 2, 4}`)**: packs up to 4 Wave32 splits per threadgroup
///   (`CubeDim(128)`) for maximum simdgroup occupancy without `sync_cube()` barriers.
/// - **Block-hoisted paged loop**: loads `block_table[blk_idx]` once per `block_size` tokens and
///   advances `k_base`/`v_base` linearly (eliminating per-token division, modulo, and pointer chase).
/// - **Pre-scaled `log2` domain + uniform guarded rescaling**: pre-scales `Q` by `scale * LOG2_E`,
///   uses single-cycle `f32::exp2`, and skips `exp2` + `acc *= alpha` on ~99% of tokens (`sc <= m`).
/// - **Native 1-cycle `f32::cast_from` nibble dequant** + single-load-per-block K/V sharing across
///   `gqa_grp` (`1`, `2`, or `4`) query heads.
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::implicit_saturating_sub,
    clippy::collapsible_if
)]
pub fn flash_attention_kv_rot_metal_gqa_kernel(
    q_rot: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    partial_out: &mut [f32],
    partial_ml: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    block_size: u32,
    k_row_stride_u32: u32,
    v_row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    n_splits: u32,
    #[comptime] n_blk: usize,
    #[comptime] gqa_grp: usize,
    #[comptime] v_bits: u32,
    #[comptime] has_sinks: bool,
    #[comptime] direct_out: bool,
    #[comptime] pack_splits: usize,
) {
    let b = CUBE_POS_X as usize;
    let h0 = (CUBE_POS_Y as usize) * gqa_grp;
    let sp = if comptime!(pack_splits > 1usize) {
        (CUBE_POS_Z as usize) * pack_splits + (PLANE_POS as usize)
    } else {
        CUBE_POS_Z as usize
    };
    let tid = if comptime!(pack_splits > 1usize) {
        UNIT_POS_PLANE as usize
    } else {
        UNIT_POS_X as usize
    };
    let tid_u32 = tid as u32;

    let hd = comptime!(n_blk * 32usize);
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h0 / (nh / nkv);
    let bs = block_size as usize;
    let k_stride = k_row_stride_u32 as usize;
    let v_stride = v_row_stride_u32 as usize;
    let k_step = nkv * k_stride;
    let v_step = nkv * v_stride;
    let scale_log2 = scale * LOG2_E;

    let kv_len = (pos_start as usize) + b + 1usize;
    let win = window_size as usize;
    let t_min = if win > 0usize && kv_len > win {
        kv_len - win
    } else {
        0usize
    };
    let span = kv_len - t_min;
    let splits_u = n_splits as usize;
    let chunk = span.div_ceil(splits_u);
    let t_start = (t_min + sp * chunk).min(kv_len);
    let t_end = (t_start + chunk).min(kv_len);

    let h1 = h0 + 1usize;
    let h2 = h0 + 2usize;
    let h3 = h0 + 3usize;
    let qb0 = (b * nh + h0) * hd + tid;
    let qb1 = (b * nh + h1) * hd + tid;
    let qb2 = (b * nh + h2) * hd + tid;
    let qb3 = (b * nh + h3) * hd + tid;

    let mut q0 = Array::<f32>::new(comptime!(n_blk));
    let mut a0 = Array::<f32>::new(comptime!(n_blk));
    let mut q1 = Array::<f32>::new(comptime!(if gqa_grp >= 2usize { n_blk } else { 1usize }));
    let mut a1 = Array::<f32>::new(comptime!(if gqa_grp >= 2usize { n_blk } else { 1usize }));
    let mut q2 = Array::<f32>::new(comptime!(if gqa_grp >= 4usize { n_blk } else { 1usize }));
    let mut a2 = Array::<f32>::new(comptime!(if gqa_grp >= 4usize { n_blk } else { 1usize }));
    let mut q3 = Array::<f32>::new(comptime!(if gqa_grp >= 4usize { n_blk } else { 1usize }));
    let mut a3 = Array::<f32>::new(comptime!(if gqa_grp >= 4usize { n_blk } else { 1usize }));

    #[unroll]
    for blk in 0..comptime!(n_blk) {
        let off = blk * 32usize;
        q0[blk] = q_rot[qb0 + off] * scale_log2;
        a0[blk] = 0.0f32;
        if comptime!(gqa_grp >= 2usize) {
            q1[blk] = q_rot[qb1 + off] * scale_log2;
            a1[blk] = 0.0f32;
        }
        if comptime!(gqa_grp >= 4usize) {
            q2[blk] = q_rot[qb2 + off] * scale_log2;
            a2[blk] = 0.0f32;
            q3[blk] = q_rot[qb3 + off] * scale_log2;
            a3[blk] = 0.0f32;
        }
    }

    let mut m0 = f32::new(-1.0e30);
    let mut l0 = 0.0f32;
    let mut m1 = f32::new(-1.0e30);
    let mut l1 = 0.0f32;
    let mut m2 = f32::new(-1.0e30);
    let mut l2 = 0.0f32;
    let mut m3 = f32::new(-1.0e30);
    let mut l3 = 0.0f32;
    if comptime!(has_sinks) {
        if sp == 0usize {
            m0 = sinks[h0] * LOG2_E;
            l0 = 1.0f32;
            if comptime!(gqa_grp >= 2usize) {
                m1 = sinks[h1] * LOG2_E;
                l1 = 1.0f32;
            }
            if comptime!(gqa_grp >= 4usize) {
                m2 = sinks[h2] * LOG2_E;
                l2 = 1.0f32;
                m3 = sinks[h3] * LOG2_E;
                l3 = 1.0f32;
            }
        }
    }

    // K is always KV_Q4_H: `n_blk / 4` scale words followed by `4 * n_blk` packed nibble words.
    let k_scale_words = comptime!(n_blk / 4usize);
    let byte_idx = tid % 16usize;
    let k_w_off = k_scale_words + (byte_idx / 4usize);
    let byte_sh = ((byte_idx % 4usize) * 8usize) as u32;
    let is_lo = tid < 16usize;
    let v_scale_words = comptime!((n_blk / 4usize).div_ceil(4usize));

    let mut cur_t = t_start;
    while cur_t < t_end {
        let blk_idx = cur_t / bs;
        let slot_start = cur_t % bs;
        let n_slots = usize::min(bs - slot_start, t_end - cur_t);
        let phys_blk = block_table[blk_idx] as usize;
        let slot_head = (phys_blk * bs + slot_start) * nkv + kv_h;
        let mut k_base = slot_head * k_stride;
        let mut v_base = slot_head * v_stride;

        for _s in 0..n_slots {
            let mut dot0 = 0.0f32;
            let mut dot1 = 0.0f32;
            let mut dot2 = 0.0f32;
            let mut dot3 = 0.0f32;

            #[unroll]
            for sg in 0..comptime!(k_scale_words) {
                let ksw = k_cache[k_base + sg];
                #[unroll]
                for sub in 0..4usize {
                    let blk = sg * 4usize + sub;
                    let ks = unpack_ue5m3(ksw >> ((sub * 8usize) as u32));
                    let kb = (k_cache[k_base + k_w_off + blk * 4usize] >> byte_sh) & 0xFFu32;
                    let knib = select(is_lo, kb & 0xFu32, kb >> 4u32);
                    let kf = ks * u4_to_signed_f32_magic(knib);
                    dot0 = fma(q0[blk], kf, dot0);
                    if comptime!(gqa_grp >= 2usize) {
                        dot1 = fma(q1[blk], kf, dot1);
                    }
                    if comptime!(gqa_grp >= 4usize) {
                        dot2 = fma(q2[blk], kf, dot2);
                        dot3 = fma(q3[blk], kf, dot3);
                    }
                }
            }

            // Uniform guarded log2 softmax update (zero branch divergence across the simdgroup).
            let sc0 = plane_sum(dot0);
            let p0 = if sc0 > m0 {
                if l0 > 0.0f32 {
                    let al0 = f32::exp2(m0 - sc0);
                    l0 = fma(l0, al0, 1.0f32);
                    #[unroll]
                    for blk in 0..comptime!(n_blk) {
                        a0[blk] = a0[blk] * al0;
                    }
                } else {
                    l0 = 1.0f32;
                }
                m0 = sc0;
                1.0f32
            } else {
                let p = f32::exp2(sc0 - m0);
                l0 += p;
                p
            };

            let mut p1 = 0.0f32;
            if comptime!(gqa_grp >= 2usize) {
                let sc1 = plane_sum(dot1);
                p1 = if sc1 > m1 {
                    if l1 > 0.0f32 {
                        let al1 = f32::exp2(m1 - sc1);
                        l1 = fma(l1, al1, 1.0f32);
                        #[unroll]
                        for blk in 0..comptime!(n_blk) {
                            a1[blk] = a1[blk] * al1;
                        }
                    } else {
                        l1 = 1.0f32;
                    }
                    m1 = sc1;
                    1.0f32
                } else {
                    let p = f32::exp2(sc1 - m1);
                    l1 += p;
                    p
                };
            }

            let mut p2 = 0.0f32;
            let mut p3 = 0.0f32;
            if comptime!(gqa_grp >= 4usize) {
                let sc2 = plane_sum(dot2);
                p2 = if sc2 > m2 {
                    if l2 > 0.0f32 {
                        let al2 = f32::exp2(m2 - sc2);
                        l2 = fma(l2, al2, 1.0f32);
                        #[unroll]
                        for blk in 0..comptime!(n_blk) {
                            a2[blk] = a2[blk] * al2;
                        }
                    } else {
                        l2 = 1.0f32;
                    }
                    m2 = sc2;
                    1.0f32
                } else {
                    let p = f32::exp2(sc2 - m2);
                    l2 += p;
                    p
                };

                let sc3 = plane_sum(dot3);
                p3 = if sc3 > m3 {
                    if l3 > 0.0f32 {
                        let al3 = f32::exp2(m3 - sc3);
                        l3 = fma(l3, al3, 1.0f32);
                        #[unroll]
                        for blk in 0..comptime!(n_blk) {
                            a3[blk] = a3[blk] * al3;
                        }
                    } else {
                        l3 = 1.0f32;
                    }
                    m3 = sc3;
                    1.0f32
                } else {
                    let p = f32::exp2(sc3 - m3);
                    l3 += p;
                    p
                };
            }

            if comptime!(v_bits == 4u32) {
                #[unroll]
                for sg in 0..comptime!(k_scale_words) {
                    let vsw = v_cache[v_base + sg];
                    #[unroll]
                    for sub in 0..4usize {
                        let blk = sg * 4usize + sub;
                        let vs = unpack_ue5m3(vsw >> ((sub * 8usize) as u32));
                        let vb = (v_cache[v_base + k_w_off + blk * 4usize] >> byte_sh) & 0xFFu32;
                        let vnib = select(is_lo, vb & 0xFu32, vb >> 4u32);
                        let vf = vs * u4_to_signed_f32_magic(vnib);
                        a0[blk] = fma(p0, vf, a0[blk]);
                        if comptime!(gqa_grp >= 2usize) {
                            a1[blk] = fma(p1, vf, a1[blk]);
                        }
                        if comptime!(gqa_grp >= 4usize) {
                            a2[blk] = fma(p2, vf, a2[blk]);
                            a3[blk] = fma(p3, vf, a3[blk]);
                        }
                    }
                }
            } else if comptime!(v_bits == 3u32) {
                let vsw = v_cache[v_base];
                #[unroll]
                for grp in 0..comptime!(n_blk / 4usize) {
                    let vs = unpack_ue5m3(vsw >> ((grp * 8usize) as u32));
                    #[unroll]
                    for sub in 0..4usize {
                        let blk = grp * 4usize + sub;
                        let pb = v_base + v_scale_words + blk * 3usize;
                        let w2 = v_cache[pb];
                        let w1 = v_cache[pb + 1usize];
                        let w0 = v_cache[pb + 2usize];
                        let code = (((w2 >> tid_u32) & 1u32) << 2u32)
                            | (((w1 >> tid_u32) & 1u32) << 1u32)
                            | ((w0 >> tid_u32) & 1u32);
                        let vf = metal_kv_q3_centroid(code) * vs;
                        a0[blk] = fma(p0, vf, a0[blk]);
                        if comptime!(gqa_grp >= 2usize) {
                            a1[blk] = fma(p1, vf, a1[blk]);
                        }
                        if comptime!(gqa_grp >= 4usize) {
                            a2[blk] = fma(p2, vf, a2[blk]);
                            a3[blk] = fma(p3, vf, a3[blk]);
                        }
                    }
                }
            } else {
                let vsw = v_cache[v_base];
                #[unroll]
                for grp in 0..comptime!(n_blk / 4usize) {
                    let vs = unpack_ue5m3(vsw >> ((grp * 8usize) as u32));
                    #[unroll]
                    for sub in 0..4usize {
                        let blk = grp * 4usize + sub;
                        let pb = v_base + v_scale_words + blk * 2usize;
                        let w1 = v_cache[pb];
                        let w0 = v_cache[pb + 1usize];
                        let code = (((w1 >> tid_u32) & 1u32) << 1u32) | ((w0 >> tid_u32) & 1u32);
                        let vf = metal_kv_q2_centroid(code) * vs;
                        a0[blk] = fma(p0, vf, a0[blk]);
                        if comptime!(gqa_grp >= 2usize) {
                            a1[blk] = fma(p1, vf, a1[blk]);
                        }
                        if comptime!(gqa_grp >= 4usize) {
                            a2[blk] = fma(p2, vf, a2[blk]);
                            a3[blk] = fma(p3, vf, a3[blk]);
                        }
                    }
                }
            }

            k_base += k_step;
            v_base += v_step;
        }
        cur_t += n_slots;
    }

    if comptime!(direct_out) {
        let inv_l0 = select(l0 > 0.0f32, 1.0f32 / l0, 0.0f32);
        #[unroll]
        for blk in 0..comptime!(n_blk) {
            partial_out[qb0 + blk * 32usize] = a0[blk] * inv_l0;
        }
        if comptime!(gqa_grp >= 2usize) {
            let inv_l1 = select(l1 > 0.0f32, 1.0f32 / l1, 0.0f32);
            #[unroll]
            for blk in 0..comptime!(n_blk) {
                partial_out[qb1 + blk * 32usize] = a1[blk] * inv_l1;
            }
        }
        if comptime!(gqa_grp >= 4usize) {
            let inv_l2 = select(l2 > 0.0f32, 1.0f32 / l2, 0.0f32);
            let inv_l3 = select(l3 > 0.0f32, 1.0f32 / l3, 0.0f32);
            #[unroll]
            for blk in 0..comptime!(n_blk) {
                let off = blk * 32usize;
                partial_out[qb2 + off] = a2[blk] * inv_l2;
                partial_out[qb3 + off] = a3[blk] * inv_l3;
            }
        }
    } else {
        let out_b0 = ((b * nh + h0) * splits_u + sp) * hd + tid;
        #[unroll]
        for blk in 0..comptime!(n_blk) {
            partial_out[out_b0 + blk * 32usize] = a0[blk];
        }
        if tid == 0usize {
            let ml0 = ((b * nh + h0) * splits_u + sp) * 2usize;
            partial_ml[ml0] = m0;
            partial_ml[ml0 + 1usize] = l0;
        }
        if comptime!(gqa_grp >= 2usize) {
            let out_b1 = ((b * nh + h1) * splits_u + sp) * hd + tid;
            #[unroll]
            for blk in 0..comptime!(n_blk) {
                partial_out[out_b1 + blk * 32usize] = a1[blk];
            }
            if tid == 0usize {
                let ml1 = ((b * nh + h1) * splits_u + sp) * 2usize;
                partial_ml[ml1] = m1;
                partial_ml[ml1 + 1usize] = l1;
            }
        }
        if comptime!(gqa_grp >= 4usize) {
            let out_b2 = ((b * nh + h2) * splits_u + sp) * hd + tid;
            let out_b3 = ((b * nh + h3) * splits_u + sp) * hd + tid;
            #[unroll]
            for blk in 0..comptime!(n_blk) {
                let off = blk * 32usize;
                partial_out[out_b2 + off] = a2[blk];
                partial_out[out_b3 + off] = a3[blk];
            }
            if tid == 0usize {
                let ml2 = ((b * nh + h2) * splits_u + sp) * 2usize;
                partial_ml[ml2] = m2;
                partial_ml[ml2 + 1usize] = l2;
                let ml3 = ((b * nh + h3) * splits_u + sp) * 2usize;
                partial_ml[ml3] = m3;
                partial_ml[ml3 + 1usize] = l3;
            }
        }
    }
}

/// Vectorized `float4` Split-K reduction in `log2` domain (`f32::exp2`, `head_dim % 4 == 0`).
#[cube(launch_unchecked)]
pub fn flash_attention_kv_rot_reduce_metal_kernel(
    partial_out: &[Vector<f32, Const<4>>],
    partial_ml: &[f32],
    out: &mut [Vector<f32, Const<4>>],
    n_heads: u32,
    head_dim: u32,
    n_splits: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let pdim = CUBE_DIM_X as usize;
    let hd4 = (head_dim as usize) / 4usize;
    let nh = n_heads as usize;
    let splits_u = n_splits as usize;
    let bh = b * nh + h;

    let mut m_max = f32::new(-1.0e30);
    for sp in 0..splits_u {
        let ml_base = (bh * splits_u + sp) * 2usize;
        if partial_ml[ml_base + 1usize] > 0.0f32 {
            m_max = f32::max(m_max, partial_ml[ml_base]);
        }
    }

    let mut sum_l = 0.0f32;
    for sp in 0..splits_u {
        let ml_base = (bh * splits_u + sp) * 2usize;
        let l_sp = partial_ml[ml_base + 1usize];
        if l_sp > 0.0f32 {
            sum_l += f32::exp2(partial_ml[ml_base] - m_max) * l_sp;
        }
    }

    let inv_l = select(sum_l > 0.0f32, 1.0f32 / sum_l, 0.0f32);
    let inv_v = Vector::<f32, Const<4>>::new(inv_l);
    let o_base = bh * hd4;
    let mut d4 = tid;
    while d4 < hd4 {
        let mut acc = Vector::<f32, Const<4>>::new(0.0f32);
        for sp in 0..splits_u {
            let ml_base = (bh * splits_u + sp) * 2usize;
            let l_sp = partial_ml[ml_base + 1usize];
            if l_sp > 0.0f32 {
                let w = Vector::<f32, Const<4>>::new(f32::exp2(partial_ml[ml_base] - m_max));
                let p_base = (bh * splits_u + sp) * hd4;
                acc = fma(w, partial_out[p_base + d4], acc);
            }
        }
        out[o_base + d4] = acc * inv_v;
        d4 += pdim;
    }
}
