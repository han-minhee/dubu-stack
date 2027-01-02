use super::*;

/// Apple Silicon `cmma8` (`8x8x8` `simdgroup_matrix`) tiled causal/windowed prefill attention
/// for Hadamard-rotated KV caches (`KV_Q4_H`, `K4V3`, `K4V2`) at `head_dim = 256` (`hd_chunks = 2`,
/// `21.72 KiB <= 32 KiB`) and `head_dim = 512` (`hd_chunks = 4`, `29.72 KiB <= 32 KiB`).
///
/// Streams `Q`, `K`, and `V` in `128`-dim chunks per `8 x 32` (`8` Q rows × `32` KV positions)
/// tile across `4` Wave32 simdgroups (`CubeDim = 128`) while keeping the full `O[8 x head_dim]`
/// accumulator in FP32 threadgroup memory.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
pub fn flash_attention_kv_rot_prefill_cmma8_hd256_512_kernel(
    q_rot: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    block_size: u32,
    k_row_stride_u32: u32,
    v_row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    batch: u32,
    #[comptime] hd_chunks: usize,
    #[comptime] v_bits: u32,
    #[comptime] has_sinks: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let b_base = (CUBE_POS_X as usize) * 8usize;
    let h = CUBE_POS_Y as usize;

    let hd = comptime!(hd_chunks * 128usize);
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let bs = block_size as usize;
    let k_rstride = k_row_stride_u32 as usize;
    let v_rstride = v_row_stride_u32 as usize;
    let batch_u = batch as usize;
    let pos_s = pos_start as usize;
    let win = window_size as usize;
    let scale_log2 = scale * LOG2_E;

    // 22,240 B (hd=256) or 30,432 B (hd=512) <= 32,768 B Apple Silicon threadgroup limit.
    let mut sh_q = Shared::<[f16]>::new_slice(8usize * 136usize);
    let mut sh_kv = Shared::<[f16]>::new_slice(128usize * 36usize);
    let mut sh_o = Shared::<[f32]>::new_slice(comptime!(8usize * hd_chunks * 128usize));
    let mut sh_s = Shared::<[f32]>::new_slice(8usize * 32usize);
    let mut sh_p = Shared::<[f16]>::new_slice(8usize * 32usize);
    let mut sh_tmp = Shared::<[f32]>::new_slice(4usize * 64usize);
    let mut sh_m = Shared::<[f32]>::new_slice(8usize);
    let mut sh_l = Shared::<[f32]>::new_slice(8usize);
    let mut sh_alpha = Shared::<[f32]>::new_slice(8usize);

    #[unroll]
    for e in 0..comptime!(8usize * hd_chunks) {
        sh_o[e * 128usize + tid] = 0.0f32;
    }
    if tid < 8usize {
        if comptime!(has_sinks) {
            sh_m[tid] = sinks[h] * LOG2_E;
            sh_l[tid] = 1.0f32;
        } else {
            sh_m[tid] = f32::new(-1.0e30);
            sh_l[tid] = 0.0f32;
        }
    }
    sync_cube();

    let max_b = if b_base + 7usize < batch_u {
        b_base + 7usize
    } else {
        batch_u - 1usize
    };
    let max_kv = pos_s + max_b + 1usize;
    let first_kv_len = pos_s + b_base + 1usize;
    let mut t_base = if win > 0usize && first_kv_len > win {
        first_kv_len - win
    } else {
        0usize
    };

    let tmp_base = p * 64usize;
    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b0_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };

    // 8 threads/row × 2 passes = 32 KV rows for each 128-dim chunk.
    let kv_r_in = tid / 8usize;
    let kv_sub = tid % 8usize;
    let kv_blk = kv_sub / 2usize;
    let kv_pair = kv_sub % 2usize;
    let kv_sc_shift = (kv_blk * 8usize) as u32;
    let kv_d_lo = kv_blk * 32usize + kv_pair * 8usize;
    let kv_d_hi = kv_blk * 32usize + 16usize + kv_pair * 8usize;
    let av_d_base = kv_blk * 32usize + kv_pair * 16usize;
    let av_half_sh = (kv_pair * 16usize) as u32;
    let k_scale_words = comptime!(hd_chunks);

    while t_base < max_kv {
        // 1+2. Stream Q_chunk[8 x 128] and K_chunk[32 x 128] across `hd_chunks` to accumulate S[8 x 32].
        // Simdgroup `p` (0..4) owns the 8x8 tile for K columns `[p*8 .. p*8 + 8]`.
        let c_s = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            8usize,
            8usize,
            8usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        let k_row_off = (p * 8usize) * 136usize;

        #[unroll]
        for dc in 0..comptime!(hd_chunks) {
            let d_chunk_off = dc * 128usize;
            // Load Q_chunk[8 x 128] (8 elems/thread).
            #[unroll]
            for e in 0..8usize {
                let idx = e * 128usize + tid;
                let qr = idx / 128usize;
                let qd = idx % 128usize;
                let gb = b_base + qr;
                sh_q[qr * 136usize + qd] = if gb < batch_u {
                    f16::cast_from(q_rot[(gb * nh + h) * hd + d_chunk_off + qd])
                } else {
                    f16::new(0.0)
                };
            }
            // Dequantize K_chunk[32 x 128] into sh_kv[tk * 136 + d].
            let k_w_base = k_scale_words + (dc * 4usize + kv_blk) * 4usize + kv_pair * 2usize;
            #[unroll]
            for pass in 0..2usize {
                let tk = pass * 16usize + kv_r_in;
                let kv_pos = t_base + tk;
                let sh_row = tk * 136usize;
                if kv_pos < max_kv {
                    let blk_idx = kv_pos / bs;
                    let slot = kv_pos % bs;
                    let phys_blk = block_table[blk_idx] as usize;
                    let row_base = ((phys_blk * bs + slot) * nkv + kv_h) * k_rstride;
                    let s = unpack_ue5m3(k_cache[row_base + dc] >> kv_sc_shift);
                    #[unroll]
                    for wi in 0..2usize {
                        let word = k_cache[row_base + k_w_base + wi];
                        #[unroll]
                        for bi in 0..4usize {
                            let byte = (word >> ((bi * 8usize) as u32)) & 0xFFu32;
                            let nib_l = byte & 0x0Fu32;
                            let nib_h = byte >> 4u32;
                            let e_off = wi * 4usize + bi;
                            sh_kv[sh_row + kv_d_lo + e_off] =
                                f16::cast_from(s * u4_to_signed_f32_magic(nib_l));
                            sh_kv[sh_row + kv_d_hi + e_off] =
                                f16::cast_from(s * u4_to_signed_f32_magic(nib_h));
                        }
                    }
                } else {
                    let z = f16::new(0.0);
                    #[unroll]
                    for e in 0..8usize {
                        sh_kv[sh_row + kv_d_lo + e] = z;
                        sh_kv[sh_row + kv_d_hi + e] = z;
                    }
                }
            }
            sync_cube();

            #[unroll]
            for d_sub in 0..16usize {
                let d_off = d_sub * 8usize;
                cmma::load(&mut a_mat, sh_q.slice(d_off, 1088usize), 136u32);
                cmma::load(
                    &mut b0_mat,
                    sh_kv.slice(k_row_off + d_off, 4608usize),
                    136u32,
                );
                cmma::execute(&a_mat, &b0_mat, &c_s, &c_s);
            }
            sync_cube();
        }

        cmma::store(
            sh_tmp.slice_mut(tmp_base, tmp_base + 64usize),
            &c_s,
            8u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..2usize {
            let idx = lane + e * 32usize;
            let sr = idx / 8usize;
            let sc = p * 8usize + (idx % 8usize);
            sh_s[sr * 32usize + sc] = sh_tmp[tmp_base + idx] * scale_log2;
        }
        sync_cube();

        // 3. Causal + sliding-window online log2 softmax per Q row (8 rows x 16 threads/row = 128).
        {
            let r = tid / 16usize;
            let t_in_row = tid % 16usize;
            let gb = b_base + r;
            let row_valid = gb < batch_u;
            let pos_q = pos_s + gb;
            let t_win_q = if win > 0usize && pos_q + 1usize > win {
                pos_q + 1usize - win
            } else {
                0usize
            };
            let s_row = r * 32usize;
            let j_base = t_in_row * 2usize;
            let mut m_loc = f32::new(-1.0e30);
            #[unroll]
            for jj in 0..2usize {
                let j = j_base + jj;
                let kv_pos = t_base + j;
                let ok = row_valid && (kv_pos < max_kv) && (kv_pos >= t_win_q) && (kv_pos <= pos_q);
                let val = select(ok, sh_s[s_row + j], f32::new(-1.0e30));
                m_loc = f32::max(m_loc, val);
            }
            m_loc = f32::max(m_loc, plane_shuffle_xor(m_loc, 8u32));
            m_loc = f32::max(m_loc, plane_shuffle_xor(m_loc, 4u32));
            m_loc = f32::max(m_loc, plane_shuffle_xor(m_loc, 2u32));
            m_loc = f32::max(m_loc, plane_shuffle_xor(m_loc, 1u32));

            let m_old = sh_m[r];
            let m_new = f32::max(m_old, m_loc);
            let old_valid = m_old > -1.0e29_f32;
            let alpha = select(old_valid, f32::exp2(m_old - m_new), 0.0f32);
            let m_new_valid = m_new > -1.0e29_f32;

            let mut l_tile = 0.0f32;
            #[unroll]
            for jj in 0..2usize {
                let j = j_base + jj;
                let kv_pos = t_base + j;
                let ok = row_valid
                    && m_new_valid
                    && (kv_pos < max_kv)
                    && (kv_pos >= t_win_q)
                    && (kv_pos <= pos_q);
                let p_val = select(ok, f32::exp2(sh_s[s_row + j] - m_new), 0.0f32);
                sh_p[s_row + j] = f16::cast_from(p_val);
                l_tile += p_val;
            }
            l_tile += plane_shuffle_xor(l_tile, 8u32);
            l_tile += plane_shuffle_xor(l_tile, 4u32);
            l_tile += plane_shuffle_xor(l_tile, 2u32);
            l_tile += plane_shuffle_xor(l_tile, 1u32);

            if t_in_row == 0usize {
                sh_alpha[r] = alpha;
                sh_m[r] = m_new;
                sh_l[r] = sh_l[r] * alpha + l_tile;
            }
        }
        sync_cube();

        // 4. Rescale sh_o[8 x hd] by alpha.
        #[unroll]
        for e in 0..comptime!(8usize * hd_chunks) {
            let idx = e * 128usize + tid;
            let qr = idx / hd;
            sh_o[idx] = sh_o[idx] * sh_alpha[qr];
        }

        // 5. Stream V_chunk[32 x 128] transposed into sh_kv[d * 36 + tk] and accumulate O += P @ V.
        #[unroll]
        for dc in 0..comptime!(hd_chunks) {
            let d_chunk_off = dc * 128usize;
            if comptime!(v_bits == 4u32) {
                let v_w_base = k_scale_words + (dc * 4usize + kv_blk) * 4usize + kv_pair * 2usize;
                #[unroll]
                for pass in 0..2usize {
                    let tk = pass * 16usize + kv_r_in;
                    let kv_pos = t_base + tk;
                    if kv_pos < max_kv {
                        let blk_idx = kv_pos / bs;
                        let slot = kv_pos % bs;
                        let phys_blk = block_table[blk_idx] as usize;
                        let row_base = ((phys_blk * bs + slot) * nkv + kv_h) * v_rstride;
                        let s = unpack_ue5m3(v_cache[row_base + dc] >> kv_sc_shift);
                        #[unroll]
                        for wi in 0..2usize {
                            let word = v_cache[row_base + v_w_base + wi];
                            #[unroll]
                            for bi in 0..4usize {
                                let byte = (word >> ((bi * 8usize) as u32)) & 0xFFu32;
                                let nib_l = byte & 0x0Fu32;
                                let nib_h = byte >> 4u32;
                                let e_off = wi * 4usize + bi;
                                sh_kv[(kv_d_lo + e_off) * 36usize + tk] =
                                    f16::cast_from(s * u4_to_signed_f32_magic(nib_l));
                                sh_kv[(kv_d_hi + e_off) * 36usize + tk] =
                                    f16::cast_from(s * u4_to_signed_f32_magic(nib_h));
                            }
                        }
                    } else {
                        let z = f16::new(0.0);
                        #[unroll]
                        for e in 0..8usize {
                            sh_kv[(kv_d_lo + e) * 36usize + tk] = z;
                            sh_kv[(kv_d_hi + e) * 36usize + tk] = z;
                        }
                    }
                }
            } else {
                let dc_sc_shift = (dc * 8usize) as u32;
                let sub_blk = dc * 4usize + kv_blk;
                #[unroll]
                for pass in 0..2usize {
                    let tk = pass * 16usize + kv_r_in;
                    let kv_pos = t_base + tk;
                    if kv_pos < max_kv {
                        let blk_idx = kv_pos / bs;
                        let slot = kv_pos % bs;
                        let phys_blk = block_table[blk_idx] as usize;
                        let row_base = ((phys_blk * bs + slot) * nkv + kv_h) * v_rstride;
                        let vs = unpack_ue5m3(v_cache[row_base] >> dc_sc_shift);
                        if comptime!(v_bits == 3u32) {
                            let pb = row_base + 1usize + sub_blk * 3usize;
                            let w2 = v_cache[pb] >> av_half_sh;
                            let w1 = v_cache[pb + 1usize] >> av_half_sh;
                            let w0 = v_cache[pb + 2usize] >> av_half_sh;
                            let m0 = 0.2451f32 * vs;
                            let m1 = 0.7560f32 * vs;
                            let m2 = 1.3440f32 * vs;
                            let m3 = 2.1519f32 * vs;
                            #[unroll]
                            for i in 0..16usize {
                                let sh_i = i as u32;
                                let sign_pos = ((w2 >> sh_i) & 1u32) != 0u32;
                                let lo2 = (((w1 >> sh_i) & 1u32) << 1u32) | ((w0 >> sh_i) & 1u32);
                                let mag_idx = select(sign_pos, lo2, 3u32 - lo2);
                                let m01 = select(mag_idx == 0u32, m0, m1);
                                let m23 = select(mag_idx == 2u32, m2, m3);
                                let mag = select(mag_idx < 2u32, m01, m23);
                                sh_kv[(av_d_base + i) * 36usize + tk] =
                                    f16::cast_from(select(sign_pos, mag, -mag));
                            }
                        } else {
                            let pb = row_base + 1usize + sub_blk * 2usize;
                            let w1 = v_cache[pb] >> av_half_sh;
                            let w0 = v_cache[pb + 1usize] >> av_half_sh;
                            let m_in = 0.4528f32 * vs;
                            let m_out = 1.5104f32 * vs;
                            #[unroll]
                            for i in 0..16usize {
                                let sh_i = i as u32;
                                let b1 = (w1 >> sh_i) & 1u32;
                                let b0 = (w0 >> sh_i) & 1u32;
                                let sign_pos = b1 != 0u32;
                                let is_outer = b1 == b0;
                                let mag = select(is_outer, m_out, m_in);
                                sh_kv[(av_d_base + i) * 36usize + tk] =
                                    f16::cast_from(select(sign_pos, mag, -mag));
                            }
                        }
                    } else {
                        let z = f16::new(0.0);
                        #[unroll]
                        for i in 0..16usize {
                            sh_kv[(av_d_base + i) * 36usize + tk] = z;
                        }
                    }
                }
            }
            sync_cube();

            // Simdgroup `p` (0..4) owns 8 Q rows × 32 D cols (`d0 = p * 32`, 2 pairs of 8x8 tiles).
            #[unroll]
            for d_pair in 0..2usize {
                let d0 = p * 32usize + d_pair * 16usize;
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
                    cmma::load(&mut a_mat, sh_p.slice(k_off, 256usize), 32u32);
                    cmma::load(
                        &mut b0_mat,
                        sh_kv.slice(d0 * 36usize + k_off, 4608usize),
                        36u32,
                    );
                    cmma::load(
                        &mut b1_mat,
                        sh_kv.slice((d0 + 8usize) * 36usize + k_off, 4608usize),
                        36u32,
                    );
                    cmma::execute(&a_mat, &b0_mat, &c_o0, &c_o0);
                    cmma::execute(&a_mat, &b1_mat, &c_o1, &c_o1);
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
                    let orow = idx / 8usize;
                    let ocol = d_chunk_off + d0 + (idx % 8usize);
                    sh_o[orow * hd + ocol] += sh_tmp[tmp_base + idx];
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
                    let orow = idx / 8usize;
                    let ocol = d_chunk_off + d0 + 8usize + (idx % 8usize);
                    sh_o[orow * hd + ocol] += sh_tmp[tmp_base + idx];
                }
                sync_plane();
            }
            sync_cube();
        }

        t_base += 32usize;
    }

    // 6. Normalize sh_o / sh_l and write out[(b_base + r) * nh * hd + h * hd + d].
    #[unroll]
    for e in 0..comptime!(8usize * hd_chunks) {
        let idx = e * 128usize + tid;
        let qr = idx / hd;
        let qd = idx % hd;
        let gb = b_base + qr;
        if gb < batch_u {
            let l_val = sh_l[qr];
            let inv_l = select(l_val > 0.0f32, 1.0f32 / l_val, 0.0f32);
            out[(gb * nh + h) * hd + qd] = sh_o[idx] * inv_l;
        }
    }
}
