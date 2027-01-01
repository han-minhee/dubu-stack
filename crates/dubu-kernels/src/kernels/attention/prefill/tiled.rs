use super::*;

/// Q-tiled Multi-Plane Prefill FlashAttention (`CubeDim::new_1d(256)`, 2 Q tokens/plane, `BC = 4`).
/// Cooperatively loads and dequantizes `4` K/V rows into shared memory (`8–16 KiB` LDS -> 4 WGs/CU)
/// so `8` (Wave64) or `16` (Wave32) Q tokens reuse every KV block without redundant dequantization.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn flash_attention_prefill_tiled_kernel(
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

    let mut m_a = f32::new(-1.0e30);
    let mut l_a = f32::new(0.0);
    let mut m_b = f32::new(-1.0e30);
    let mut l_b = f32::new(0.0);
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

/// Q-tiled Multi-Plane Prefill FlashAttention for `head_dim == 64` (`bc=16`) or `128` (`bc=8`).
/// Keeps LDS at `8 KiB` (`1024 * 4B * 2`) with `1` cooperative load pass per KV tile.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn flash_attention_prefill_tiled_narrow_kernel(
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

    let mut m_a = f32::new(-1.0e30);
    let mut l_a = f32::new(0.0);
    let mut m_b = f32::new(-1.0e30);
    let mut l_b = f32::new(0.0);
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
