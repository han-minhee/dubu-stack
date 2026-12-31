use super::*;

/// Tiled hardware CMMA (`8x8x8` `f16 -> f32`) causal online-softmax prefill FlashAttention
/// for Apple Silicon (`<= 32 KiB` threadgroup memory, `plane_dim == 32`, `Br = 16, Bc = 32, CubeDim = 128`).
/// Uses 32-col K/V slabs (`31,680 B` total shared memory at `head_dim = 256`), `log2`-domain `exp2`
/// softmax, and supports `F16`/`Q8_0`, sliding-window (`window_size`), attention sinks, and
/// `head_dim` in `{64, 128, 256}`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
pub(in super::super) fn flash_attention_prefill_cmma8_w32_kernel(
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
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let b_base = (CUBE_POS_X as usize) * 16usize;
    let h = CUBE_POS_Y as usize;

    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let bs = block_size as usize;
    let rstride = row_stride_u32 as usize;
    let batch_u = batch as usize;
    let pos_s = pos_start as usize;
    let win = window_size as usize;
    let scale_log2 = scale * core::f32::consts::LOG2_E;
    let q_stride = comptime!(hd_c + 8usize);
    let n_slabs = comptime!(hd_c / 32usize);

    let mut sh_q = Shared::<[f16]>::new_slice(comptime!(16usize * (hd_c + 8usize)));
    // Reused as K[32 x 40] during Q@K^T and V^T[32 x 36] during P@V per 32-col slab.
    let mut sh_kv = Shared::<[f16]>::new_slice(32usize * 40usize);
    let mut sh_o = Shared::<[f32]>::new_slice(comptime!(16usize * hd_c));
    let mut sh_s = Shared::<[f32]>::new_slice(16usize * 32usize);
    let mut sh_p = Shared::<[f16]>::new_slice(16usize * 32usize);
    let mut sh_tmp = Shared::<[f32]>::new_slice(4usize * 64usize);
    let mut sh_m = Shared::<[f32]>::new_slice(16usize);
    let mut sh_l = Shared::<[f32]>::new_slice(16usize);
    let mut sh_alpha = Shared::<[f32]>::new_slice(16usize);

    let q_iters = comptime!((16usize * hd_c) / 128usize);
    #[unroll]
    for e in 0..q_iters {
        let idx = e * 128usize + tid;
        let qr = idx / hd_c;
        let qd = idx % hd_c;
        let gb = b_base + qr;
        sh_q[qr * q_stride + qd] = if gb < batch_u {
            f16::cast_from(q[(gb * nh + h) * hd_c + qd])
        } else {
            f16::new(0.0)
        };
        sh_o[idx] = 0.0f32;
    }
    if tid < 16usize {
        if has_sinks {
            sh_m[tid] = sinks[h] * core::f32::consts::LOG2_E;
            sh_l[tid] = 1.0f32;
        } else {
            sh_m[tid] = f32::new(-1.0e30);
            sh_l[tid] = 0.0f32;
        }
    }
    sync_cube();

    let b_last = select(
        b_base + 15usize < batch_u,
        b_base + 15usize,
        batch_u - 1usize,
    );
    let max_kv = pos_s + b_last + 1usize;
    let first_kv_len = pos_s + b_base + 1usize;
    let t_min = if win > 0usize && first_kv_len > win {
        first_kv_len - win
    } else {
        0usize
    };

    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };

    // Wave `p in 0..4` owns an `8x16` block of `S[16x32]` and `[16x32]` output slab:
    let qr_blk = (p / 2usize) * 8usize;
    let dc_blk = (p % 2usize) * 16usize;
    let tmp_base = p * 64usize;

    // 128 threads cooperatively load [32 rows x 32 cols] per slab (8 elems/thread):
    let tk = tid / 4usize;
    let kc_grp = tid % 4usize;
    let d_loc = kc_grp * 8usize;

    let mut t_base = t_min;
    while t_base < max_kv {
        let c_s0 = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            8usize,
            8usize,
            8usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        let c_s1 = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            8usize,
            8usize,
            8usize,
            MatrixLayout::Undefined,
            0.0f32,
        );

        let kv_pos = t_base + tk;
        let k_valid = kv_pos < max_kv;
        let row_base = if k_valid {
            let blk_idx = kv_pos / bs;
            let slot = kv_pos % bs;
            let phys_blk = block_table[blk_idx] as usize;
            ((phys_blk * bs + slot) * nkv + kv_h) * rstride
        } else {
            0usize
        };

        // 1. Slabbed K load + Q @ K^T across 4 waves (no cross-wave reduction needed).
        #[unroll]
        for slab in 0..n_slabs {
            if k_valid {
                if kv_q8 {
                    let sub_off = row_base + slab * 9usize;
                    let sc = unpack_f16_lo(k_cache[sub_off]);
                    let q_w_base = sub_off + 1usize + kc_grp * 2usize;
                    #[unroll]
                    for wi in 0..2usize {
                        let word = k_cache[q_w_base + wi];
                        #[unroll]
                        for bi in 0..4usize {
                            let qv = sign_extend_i8(word >> ((bi * 8usize) as u32));
                            sh_kv[tk * 40usize + d_loc + wi * 4usize + bi] =
                                f16::cast_from(sc * qv);
                        }
                    }
                } else {
                    let w_base = row_base + (slab * 32usize + d_loc) / 2usize;
                    #[unroll]
                    for wi in 0..4usize {
                        let word = k_cache[w_base + wi];
                        sh_kv[tk * 40usize + d_loc + wi * 2usize] =
                            f16::cast_from(unpack_f16_lo(word));
                        sh_kv[tk * 40usize + d_loc + wi * 2usize + 1usize] =
                            f16::cast_from(unpack_f16_hi(word));
                    }
                }
            } else {
                let z = f16::new(0.0);
                #[unroll]
                for ei in 0..8usize {
                    sh_kv[tk * 40usize + d_loc + ei] = z;
                }
            }
            sync_cube();

            #[unroll]
            for k_sub in 0..4usize {
                let k_loc = k_sub * 8usize;
                let d_global = slab * 32usize + k_loc;
                cmma::load(
                    &mut a_mat,
                    sh_q.slice(
                        qr_blk * q_stride + d_global,
                        comptime!(16usize * (hd_c + 8usize)),
                    ),
                    q_stride as u32,
                );
                cmma::load(
                    &mut b_mat,
                    sh_kv.slice(dc_blk * 40usize + k_loc, 32usize * 40usize),
                    40u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_s0, &c_s0);
                cmma::load(
                    &mut b_mat,
                    sh_kv.slice((dc_blk + 8usize) * 40usize + k_loc, 32usize * 40usize),
                    40u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_s1, &c_s1);
            }
            sync_cube();
        }

        // Store each wave's 8x16 score block directly into sh_s[16 x 32].
        cmma::store(
            sh_tmp.slice_mut(tmp_base, tmp_base + 64usize),
            &c_s0,
            8u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..2usize {
            let idx = lane + e * 32usize;
            let sr = qr_blk + idx / 8usize;
            let sc_col = dc_blk + (idx % 8usize);
            sh_s[sr * 32usize + sc_col] = sh_tmp[tmp_base + idx] * scale_log2;
        }
        sync_plane();

        cmma::store(
            sh_tmp.slice_mut(tmp_base, tmp_base + 64usize),
            &c_s1,
            8u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..2usize {
            let idx = lane + e * 32usize;
            let sr = qr_blk + idx / 8usize;
            let sc_col = dc_blk + 8usize + (idx % 8usize);
            sh_s[sr * 32usize + sc_col] = sh_tmp[tmp_base + idx] * scale_log2;
        }
        sync_cube();

        // 2. Parallel 8-lane-per-row online softmax (log2 domain) across 16 query rows.
        {
            let row = tid / 8usize;
            let c_g = tid % 8usize;
            let j_base = c_g * 4usize;
            let gb = b_base + row;
            let row_valid = gb < batch_u;
            let pos_q = pos_s + gb;
            let t_lo = if win > 0usize && pos_q + 1usize > win {
                pos_q + 1usize - win
            } else {
                0usize
            };

            let s_row = row * 32usize + j_base;
            let k0 = t_base + j_base;
            let k1 = k0 + 1usize;
            let k2 = k0 + 2usize;
            let k3 = k0 + 3usize;
            let ok0 = row_valid && (k0 < max_kv) && (k0 <= pos_q) && (k0 >= t_lo);
            let ok1 = row_valid && (k1 < max_kv) && (k1 <= pos_q) && (k1 >= t_lo);
            let ok2 = row_valid && (k2 < max_kv) && (k2 <= pos_q) && (k2 >= t_lo);
            let ok3 = row_valid && (k3 < max_kv) && (k3 <= pos_q) && (k3 >= t_lo);
            let v0 = select(ok0, sh_s[s_row], f32::new(-1.0e30));
            let v1 = select(ok1, sh_s[s_row + 1usize], f32::new(-1.0e30));
            let v2 = select(ok2, sh_s[s_row + 2usize], f32::new(-1.0e30));
            let v3 = select(ok3, sh_s[s_row + 3usize], f32::new(-1.0e30));
            let mut m_loc = f32::max(f32::max(v0, v1), f32::max(v2, v3));
            m_loc = f32::max(m_loc, plane_shuffle_xor(m_loc, 4u32));
            m_loc = f32::max(m_loc, plane_shuffle_xor(m_loc, 2u32));
            m_loc = f32::max(m_loc, plane_shuffle_xor(m_loc, 1u32));

            let m_old = sh_m[row];
            let m_new = f32::max(m_old, m_loc);
            let old_valid = m_old > -1.0e29_f32;
            let alpha = select(old_valid, f32::exp2(m_old - m_new), 0.0f32);
            let m_new_valid = m_new > -1.0e29_f32;

            let p0 = select(ok0 && m_new_valid, f32::exp2(v0 - m_new), 0.0f32);
            let p1 = select(ok1 && m_new_valid, f32::exp2(v1 - m_new), 0.0f32);
            let p2 = select(ok2 && m_new_valid, f32::exp2(v2 - m_new), 0.0f32);
            let p3 = select(ok3 && m_new_valid, f32::exp2(v3 - m_new), 0.0f32);
            sh_p[s_row] = f16::cast_from(p0);
            sh_p[s_row + 1usize] = f16::cast_from(p1);
            sh_p[s_row + 2usize] = f16::cast_from(p2);
            sh_p[s_row + 3usize] = f16::cast_from(p3);

            let mut l_tile = (p0 + p1) + (p2 + p3);
            l_tile += plane_shuffle_xor(l_tile, 4u32);
            l_tile += plane_shuffle_xor(l_tile, 2u32);
            l_tile += plane_shuffle_xor(l_tile, 1u32);

            if c_g == 0usize {
                sh_alpha[row] = alpha;
                sh_m[row] = m_new;
                sh_l[row] = sh_l[row] * alpha + l_tile;
            }
        }
        sync_cube();

        // 3. Rescale sh_o by row alpha.
        #[unroll]
        for e in 0..q_iters {
            let idx = e * 128usize + tid;
            let qr = idx / hd_c;
            sh_o[idx] = sh_o[idx] * sh_alpha[qr];
        }
        sync_cube();

        // 4. Slabbed V^T load + O += P[16 x 32] @ V[32 x hd_c] (each wave owns 8x16 per slab).
        #[unroll]
        for slab in 0..n_slabs {
            if k_valid {
                if kv_q8 {
                    let sub_off = row_base + slab * 9usize;
                    let sc = unpack_f16_lo(v_cache[sub_off]);
                    let q_w_base = sub_off + 1usize + kc_grp * 2usize;
                    #[unroll]
                    for wi in 0..2usize {
                        let word = v_cache[q_w_base + wi];
                        #[unroll]
                        for bi in 0..4usize {
                            let qv = sign_extend_i8(word >> ((bi * 8usize) as u32));
                            sh_kv[(d_loc + wi * 4usize + bi) * 36usize + tk] =
                                f16::cast_from(sc * qv);
                        }
                    }
                } else {
                    let w_base = row_base + (slab * 32usize + d_loc) / 2usize;
                    #[unroll]
                    for wi in 0..4usize {
                        let word = v_cache[w_base + wi];
                        sh_kv[(d_loc + wi * 2usize) * 36usize + tk] =
                            f16::cast_from(unpack_f16_lo(word));
                        sh_kv[(d_loc + wi * 2usize + 1usize) * 36usize + tk] =
                            f16::cast_from(unpack_f16_hi(word));
                    }
                }
            } else {
                let z = f16::new(0.0);
                #[unroll]
                for ei in 0..8usize {
                    sh_kv[(d_loc + ei) * 36usize + tk] = z;
                }
            }
            sync_cube();

            let c_o0 = cmma::Matrix::<f32>::from_value(
                MatrixIdent::Accumulator,
                8usize,
                8usize,
                8usize,
                MatrixLayout::Undefined,
                0.0f32,
            );
            let c_o1 = cmma::Matrix::<f32>::from_value(
                MatrixIdent::Accumulator,
                8usize,
                8usize,
                8usize,
                MatrixLayout::Undefined,
                0.0f32,
            );
            #[unroll]
            for k_sub in 0..4usize {
                let k_off = k_sub * 8usize;
                cmma::load(
                    &mut a_mat,
                    sh_p.slice(qr_blk * 32usize + k_off, 16usize * 32usize),
                    32u32,
                );
                cmma::load(
                    &mut b_mat,
                    sh_kv.slice(dc_blk * 36usize + k_off, 32usize * 40usize),
                    36u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_o0, &c_o0);
                cmma::load(
                    &mut b_mat,
                    sh_kv.slice((dc_blk + 8usize) * 36usize + k_off, 32usize * 40usize),
                    36u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_o1, &c_o1);
            }
            cmma::store(
                sh_tmp.slice_mut(tmp_base, tmp_base + 64usize),
                &c_o0,
                8u32,
                MatrixLayout::RowMajor,
            );
            sync_plane();
            #[unroll]
            for e in 0..2usize {
                let idx = lane + e * 32usize;
                let orow = qr_blk + idx / 8usize;
                let ocol = slab * 32usize + dc_blk + (idx % 8usize);
                sh_o[orow * hd_c + ocol] += sh_tmp[tmp_base + idx];
            }
            sync_plane();
            cmma::store(
                sh_tmp.slice_mut(tmp_base, tmp_base + 64usize),
                &c_o1,
                8u32,
                MatrixLayout::RowMajor,
            );
            sync_plane();
            #[unroll]
            for e in 0..2usize {
                let idx = lane + e * 32usize;
                let orow = qr_blk + idx / 8usize;
                let ocol = slab * 32usize + dc_blk + 8usize + (idx % 8usize);
                sh_o[orow * hd_c + ocol] += sh_tmp[tmp_base + idx];
            }
            sync_cube();
        }

        t_base += 32usize;
    }

    // Final normalization and store to global out[batch, n_heads, hd_c].
    #[unroll]
    for e in 0..q_iters {
        let idx = e * 128usize + tid;
        let qr = idx / hd_c;
        let qd = idx % hd_c;
        let gb = b_base + qr;
        if gb < batch_u {
            let l_val = sh_l[qr];
            out[(gb * nh + h) * hd_c + qd] = select(l_val > 0.0f32, sh_o[idx] / l_val, 0.0f32);
        }
    }
}
