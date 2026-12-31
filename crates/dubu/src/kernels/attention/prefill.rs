use crate::kernels::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

use super::*;

/// Tiled hardware WMMA (`16x16x16` `f16 -> f32`) causal online-softmax prefill FlashAttention
/// supporting `F16` and `Q8_0` paged KV cache, sliding-window (`window_size`), attention sinks,
/// and `head_dim` in `{128, 256, 512}` on Wave32 `cmma` targets (`Br = 16, Bc = 32, CubeDim = 128`).
mod cmma8;
mod cmma8_hd512;
#[cfg(test)]
mod cmma8_lds_tests;
mod tiled;
pub(super) use cmma8::flash_attention_prefill_cmma8_w32_kernel;
pub(super) use cmma8_hd512::flash_attention_prefill_cmma8_hd512_w32_kernel;
pub(super) use tiled::flash_attention_prefill_tiled_kernel;
pub(super) use tiled::flash_attention_prefill_tiled_narrow_kernel;

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
pub(super) fn flash_attention_prefill_wmma_w32_kernel(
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
    #[comptime] v_stride: usize,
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
    let q_stride = comptime!(hd_c + 8usize);
    let n_slabs = comptime!(hd_c / 64usize);

    let mut sh_q = Shared::<[f16]>::new_slice(comptime!(16usize * (hd_c + 8usize)));
    // Reused as K[32 x 72] during Q@K^T and V^T[64 x v_stride] during P@V per 64-col slab.
    let mut sh_kv = Shared::<[f16]>::new_slice(comptime!(64usize * v_stride));
    let mut sh_o = Shared::<[f32]>::new_slice(comptime!(16usize * hd_c));
    let mut sh_s = Shared::<[f32]>::new_slice(16usize * 32usize);
    let mut sh_p = Shared::<[f16]>::new_slice(16usize * 32usize);
    let mut sh_tmp = Shared::<[f32]>::new_slice(4usize * 256usize);
    let mut sh_m = Shared::<[f32]>::new_slice(16usize);
    let mut sh_l = Shared::<[f32]>::new_slice(16usize);
    let mut sh_alpha = Shared::<[f32]>::new_slice(16usize);

    // Cooperatively load Q[16 x hd_c] -> sh_q (f16) and zero sh_o.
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
            sh_m[tid] = sinks[h];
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
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    // Thread mapping to load [32 rows x 64 cols] in 1 pass (16 elems/thread):
    let tk = tid / 4usize;
    let sub_in_slab = (tid % 4usize) / 2usize;
    let half_sub = tid % 2usize;
    let d_loc = sub_in_slab * 32usize + half_sub * 16usize;

    let mut t_base = t_min;
    while t_base < max_kv {
        let c_s0 = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        let c_s1 = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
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

        // 1. Slabbed K load + Q @ K^T accumulation across all 4 waves (16 cols/wave/slab).
        #[unroll]
        for slab in 0..n_slabs {
            if k_valid {
                if kv_q8 {
                    let q8_sub = slab * 2usize + sub_in_slab;
                    let sub_off = row_base + q8_sub * 9usize;
                    let sc = unpack_f16_lo(k_cache[sub_off]);
                    let q_w_base = sub_off + 1usize + half_sub * 4usize;
                    #[unroll]
                    for wi in 0..4usize {
                        let word = k_cache[q_w_base + wi];
                        #[unroll]
                        for bi in 0..4usize {
                            let qv = sign_extend_i8(word >> ((bi * 8usize) as u32));
                            sh_kv[tk * 72usize + d_loc + wi * 4usize + bi] =
                                f16::cast_from(sc * qv);
                        }
                    }
                } else {
                    let w_base = row_base + (slab * 64usize + d_loc) / 2usize;
                    #[unroll]
                    for wi in 0..8usize {
                        let word = k_cache[w_base + wi];
                        sh_kv[tk * 72usize + d_loc + wi * 2usize] =
                            f16::cast_from(unpack_f16_lo(word));
                        sh_kv[tk * 72usize + d_loc + wi * 2usize + 1usize] =
                            f16::cast_from(unpack_f16_hi(word));
                    }
                }
            } else {
                let z = f16::new(0.0);
                #[unroll]
                for ei in 0..16usize {
                    sh_kv[tk * 72usize + d_loc + ei] = z;
                }
            }
            sync_cube();

            let d_global = slab * 64usize + p * 16usize;
            cmma::load(
                &mut a_mat,
                sh_q.slice(d_global, comptime!(16usize * (hd_c + 8usize))),
                q_stride as u32,
            );
            cmma::load(
                &mut b_mat,
                sh_kv.slice(p * 16usize, comptime!(64usize * v_stride)),
                72u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_s0, &c_s0);
            cmma::load(
                &mut b_mat,
                sh_kv.slice(
                    16usize * 72usize + p * 16usize,
                    comptime!(64usize * v_stride),
                ),
                72u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_s1, &c_s1);
            sync_cube();
        }

        // Reduce partial scores across 4 waves into sh_s[16 x 32].
        let tmp_base = p * 256usize;
        cmma::store(
            sh_tmp.slice_mut(tmp_base, tmp_base + 256usize),
            &c_s0,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_cube();
        #[unroll]
        for e in 0..2usize {
            let idx = tid + e * 128usize;
            let sum = sh_tmp[idx]
                + sh_tmp[idx + 256usize]
                + sh_tmp[idx + 512usize]
                + sh_tmp[idx + 768usize];
            sh_s[(idx / 16usize) * 32usize + (idx % 16usize)] = sum * scale;
        }
        sync_cube();

        cmma::store(
            sh_tmp.slice_mut(tmp_base, tmp_base + 256usize),
            &c_s1,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_cube();
        #[unroll]
        for e in 0..2usize {
            let idx = tid + e * 128usize;
            let sum = sh_tmp[idx]
                + sh_tmp[idx + 256usize]
                + sh_tmp[idx + 512usize]
                + sh_tmp[idx + 768usize];
            sh_s[(idx / 16usize) * 32usize + 16usize + (idx % 16usize)] = sum * scale;
        }
        sync_cube();

        // 2. Parallel 8-lane-per-row online softmax across 16 query rows.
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
            let alpha = select(old_valid, f32::exp(m_old - m_new), 0.0f32);
            let m_new_valid = m_new > -1.0e29_f32;

            let p0 = select(ok0 && m_new_valid, f32::exp(v0 - m_new), 0.0f32);
            let p1 = select(ok1 && m_new_valid, f32::exp(v1 - m_new), 0.0f32);
            let p2 = select(ok2 && m_new_valid, f32::exp(v2 - m_new), 0.0f32);
            let p3 = select(ok3 && m_new_valid, f32::exp(v3 - m_new), 0.0f32);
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

        // 4. Slabbed V^T load + O += P[16 x 32] @ V[32 x hd_c] (each wave owns 16 cols per slab).
        #[unroll]
        for slab in 0..n_slabs {
            if k_valid {
                if kv_q8 {
                    let q8_sub = slab * 2usize + sub_in_slab;
                    let sub_off = row_base + q8_sub * 9usize;
                    let sc = unpack_f16_lo(v_cache[sub_off]);
                    let q_w_base = sub_off + 1usize + half_sub * 4usize;
                    #[unroll]
                    for wi in 0..4usize {
                        let word = v_cache[q_w_base + wi];
                        #[unroll]
                        for bi in 0..4usize {
                            let qv = sign_extend_i8(word >> ((bi * 8usize) as u32));
                            sh_kv[(d_loc + wi * 4usize + bi) * v_stride + tk] =
                                f16::cast_from(sc * qv);
                        }
                    }
                } else {
                    let w_base = row_base + (slab * 64usize + d_loc) / 2usize;
                    #[unroll]
                    for wi in 0..8usize {
                        let word = v_cache[w_base + wi];
                        sh_kv[(d_loc + wi * 2usize) * v_stride + tk] =
                            f16::cast_from(unpack_f16_lo(word));
                        sh_kv[(d_loc + wi * 2usize + 1usize) * v_stride + tk] =
                            f16::cast_from(unpack_f16_hi(word));
                    }
                }
            } else {
                let z = f16::new(0.0);
                #[unroll]
                for ei in 0..16usize {
                    sh_kv[(d_loc + ei) * v_stride + tk] = z;
                }
            }
            sync_cube();

            let c_o = cmma::Matrix::<f32>::from_value(
                MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                MatrixLayout::Undefined,
                0.0f32,
            );
            #[unroll]
            for k_sub in 0..2usize {
                let k_off = k_sub * 16usize;
                cmma::load(&mut a_mat, sh_p.slice(k_off, 16usize * 32usize), 32u32);
                cmma::load(
                    &mut b_mat,
                    sh_kv.slice(
                        (p * 16usize) * v_stride + k_off,
                        comptime!(64usize * v_stride),
                    ),
                    v_stride as u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_o, &c_o);
            }
            cmma::store(
                sh_tmp.slice_mut(tmp_base, tmp_base + 256usize),
                &c_o,
                16u32,
                MatrixLayout::RowMajor,
            );
            sync_plane();
            #[unroll]
            for e in 0..8usize {
                let idx = lane + e * 32usize;
                let orow = idx / 16usize;
                let ocol = slab * 64usize + p * 16usize + (idx % 16usize);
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

/// Shared-memory footprint (bytes) required by `flash_attention_prefill_wmma_w32_kernel`.
#[inline]
pub(crate) const fn wmma_flash_attn_required_lds(head_dim: usize) -> usize {
    match head_dim {
        128 => 24 * 1024,
        256 => 40 * 1024,
        512 => 62 * 1024,
        _ => usize::MAX,
    }
}

/// Shared-memory footprint (bytes) required by the Apple Silicon `cmma8` (`8x8x8`) prefill
/// FlashAttention kernels (`<= 32 KiB` threadgroup memory ceiling across all supported head dims).
#[inline]
pub(crate) const fn cmma8_flash_attn_required_lds(head_dim: usize) -> usize {
    match head_dim {
        64 => 12 * 1024,
        128 => 19 * 1024,
        256 => 32 * 1024,
        512 => 30 * 1024,
        _ => usize::MAX,
    }
}
