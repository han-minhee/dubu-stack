use crate::kernels::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

use super::*;

/// Tiled hardware WMMA (`16x16x16` `f16 -> f32`) causal online-softmax prefill FlashAttention
/// supporting `F16` and `Q8_0` paged KV cache, sliding-window (`window_size`), attention sinks,
/// and `head_dim` in `{128, 256, 512}` on Wave32 `cmma` targets (`Br = 16, Bc = 32, CubeDim = 128`).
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

/// Tiled hardware CMMA (`8x8x8` `f16 -> f32`) causal online-softmax prefill FlashAttention
/// for Apple Silicon (`<= 32 KiB` threadgroup memory, `plane_dim == 32`, `Br = 16, Bc = 32, CubeDim = 128`).
/// Uses 32-col K/V slabs (`31,680 B` total shared memory at `head_dim = 256`), `log2`-domain `exp2`
/// softmax, and supports `F16`/`Q8_0`, sliding-window (`window_size`), attention sinks, and
/// `head_dim` in `{64, 128, 256}`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
pub(super) fn flash_attention_prefill_cmma8_w32_kernel(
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

/// Tiled hardware CMMA (`8x8x8` `f16 -> f32`) causal online-softmax prefill FlashAttention
/// for `head_dim = 512` (Gemma 4 global attention) on Apple Silicon (`29,920 B < 32 KiB`
/// threadgroup memory, `plane_dim == 32`, `Br = 8, Bc = 32, CubeDim = 128`).
/// Each of the 4 simdgroups owns an `8x8` tile of `S[8x32]` and each 32-col output slab
/// with `log2`-domain `exp2` softmax, `F16`/`Q8_0` paged KV, SWA, and attention sinks.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
pub(super) fn flash_attention_prefill_cmma8_hd512_w32_kernel(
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
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let b_base = (CUBE_POS_X as usize) * 8usize;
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
    let hd_c = 512usize;
    let q_stride = 520usize;
    let n_slabs = 16usize;

    // 8*520*2 (8320) + 32*40*2 (2560) + 8*512*4 (16384) + 8*32*4 (1024) + 8*32*2 (512)
    // + 4*64*4 (1024) + 3*8*4 (96) = 29,920 B (< 32 KiB Apple threadgroup ceiling).
    let mut sh_q = Shared::<[f16]>::new_slice(8usize * 520usize);
    let mut sh_kv = Shared::<[f16]>::new_slice(32usize * 40usize);
    let mut sh_o = Shared::<[f32]>::new_slice(8usize * 512usize);
    let mut sh_s = Shared::<[f32]>::new_slice(8usize * 32usize);
    let mut sh_p = Shared::<[f16]>::new_slice(8usize * 32usize);
    let mut sh_tmp = Shared::<[f32]>::new_slice(4usize * 64usize);
    let mut sh_m = Shared::<[f32]>::new_slice(8usize);
    let mut sh_l = Shared::<[f32]>::new_slice(8usize);
    let mut sh_alpha = Shared::<[f32]>::new_slice(8usize);

    let q_iters = 32usize;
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
    if tid < 8usize {
        if has_sinks {
            sh_m[tid] = sinks[h] * core::f32::consts::LOG2_E;
            sh_l[tid] = 1.0f32;
        } else {
            sh_m[tid] = f32::new(-1.0e30);
            sh_l[tid] = 0.0f32;
        }
    }
    sync_cube();

    let b_last = select(b_base + 7usize < batch_u, b_base + 7usize, batch_u - 1usize);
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

    // Wave `p in 0..4` owns an `8x8` column slice of `S[8x32]` and each `[8x32]` output slab.
    let dc_blk = p * 8usize;
    let tmp_base = p * 64usize;

    let tk = tid / 4usize;
    let kc_grp = tid % 4usize;
    let d_loc = kc_grp * 8usize;

    let mut t_base = t_min;
    while t_base < max_kv {
        let c_s = cmma::Matrix::<f32>::from_value(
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

        // 1. Slabbed K load + Q @ K^T across 16 32-col slabs (zero cross-wave reduction).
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
                cmma::load(&mut a_mat, sh_q.slice(d_global, 8usize * 520usize), 520u32);
                cmma::load(
                    &mut b_mat,
                    sh_kv.slice(dc_blk * 40usize + k_loc, 32usize * 40usize),
                    40u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_s, &c_s);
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
            let sc_col = dc_blk + (idx % 8usize);
            sh_s[sr * 32usize + sc_col] = sh_tmp[tmp_base + idx] * scale_log2;
        }
        sync_cube();

        // 2. Parallel 8-lane-per-row online softmax (log2 domain) across 8 query rows.
        if tid < 64usize {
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

        // 4. Slabbed V^T load + O += P[8 x 32] @ V[32 x 512].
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

            let c_o = cmma::Matrix::<f32>::from_value(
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
                cmma::load(&mut a_mat, sh_p.slice(k_off, 8usize * 32usize), 32u32);
                cmma::load(
                    &mut b_mat,
                    sh_kv.slice(dc_blk * 36usize + k_off, 32usize * 40usize),
                    36u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_o, &c_o);
            }
            cmma::store(
                sh_tmp.slice_mut(tmp_base, tmp_base + 64usize),
                &c_o,
                8u32,
                MatrixLayout::RowMajor,
            );
            sync_plane();
            #[unroll]
            for e in 0..2usize {
                let idx = lane + e * 32usize;
                let orow = idx / 8usize;
                let ocol = slab * 32usize + dc_blk + (idx % 8usize);
                sh_o[orow * hd_c + ocol] += sh_tmp[tmp_base + idx];
            }
            sync_cube();
        }

        t_base += 32usize;
    }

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

#[cfg(test)]
mod cmma8_lds_tests {
    use super::*;
    use crate::kernels::backend::{BackendPreference, Device};

    #[test]
    fn apple_cmma8_prefill_fits_within_32kib_ceiling() {
        for hd in [64usize, 128, 256, 512] {
            assert!(
                cmma8_flash_attn_required_lds(hd) <= 32 * 1024,
                "head_dim={hd} must fit within Apple Silicon 32 KiB threadgroup memory"
            );
        }
        assert_eq!(cmma8_flash_attn_required_lds(96), usize::MAX);
    }

    #[test]
    fn gpu_flash_attention_prefill_cmma8_hd512_matches_cpu_ref() {
        let Ok(dev) = Device::init(BackendPreference::Auto) else {
            return;
        };
        if !dev.supports_cmma8_f16_f32 || dev.profile.plane_dim != 32 {
            return;
        }
        let batch = 16usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 512usize;
        let block_size = 16usize;
        let row_stride_u32 = head_dim / 2;

        let q: Vec<f32> = (0..batch * n_heads * head_dim)
            .map(|i| ((i as f32) * 0.031).sin() * 0.25)
            .collect();
        let k_f16: Vec<f16> = (0..batch * n_kv_heads * head_dim)
            .map(|i| f16::from_f32(((i as f32) * 0.019).cos() * 0.25))
            .collect();
        let v_f16: Vec<f16> = (0..batch * n_kv_heads * head_dim)
            .map(|i| f16::from_f32(((i as f32) * 0.027).sin() * 0.25))
            .collect();
        let pack_f16_u32 = |vals: &[f16]| -> Vec<u32> {
            vals.as_chunks::<2>()
                .0
                .iter()
                .map(|c| (c[0].to_bits() as u32) | ((c[1].to_bits() as u32) << 16))
                .collect()
        };
        let block_table: Vec<u32> = (0..batch.div_ceil(block_size) as u32).collect();
        let gq = dev.create_f32(&q);
        let gbt = dev.create_u32(&block_table);
        let gk = dev.create_u32(&pack_f16_u32(&k_f16));
        let gv = dev.create_u32(&pack_f16_u32(&v_f16));
        let gout = dev.empty_f32(batch * n_heads * head_dim);

        let scale = 1.0f32 / (head_dim as f32).sqrt();
        flash_attention_ex(
            &dev,
            &gq,
            &gbt,
            &gk,
            &gv,
            &gout,
            0,
            batch,
            n_heads,
            n_kv_heads,
            head_dim,
            block_size,
            row_stride_u32,
            false,
            AttnConfig::standard(head_dim),
        );
        let got = dev.read_f32(&gout).unwrap();

        let gqa = n_heads / n_kv_heads;
        let mut max_diff = 0.0f32;
        for b in 0..batch {
            for h in 0..n_heads {
                let kv_h = h / gqa;
                let mut scores = vec![0.0f32; b + 1];
                let mut max_s = f32::NEG_INFINITY;
                for (t, sc_slot) in scores.iter_mut().enumerate() {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        let qv = f16::from_f32(q[(b * n_heads + h) * head_dim + d]).to_f32();
                        let kv = k_f16[(t * n_kv_heads + kv_h) * head_dim + d].to_f32();
                        dot += qv * kv;
                    }
                    *sc_slot = dot * scale;
                    max_s = max_s.max(*sc_slot);
                }
                let mut denom = 0.0f32;
                let probs: Vec<f32> = scores
                    .iter()
                    .map(|&s| {
                        let p = (s - max_s).exp();
                        denom += p;
                        p
                    })
                    .collect();
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for (t, &p) in probs.iter().enumerate() {
                        acc += p * v_f16[(t * n_kv_heads + kv_h) * head_dim + d].to_f32();
                    }
                    let exp = acc / denom;
                    let actual = got[(b * n_heads + h) * head_dim + d];
                    max_diff = max_diff.max((actual - exp).abs());
                }
            }
        }
        assert!(
            max_diff < 2e-3,
            "flash_attention_prefill_cmma8_hd512 max_diff={max_diff}"
        );
    }
}

/// Q-tiled Multi-Plane Prefill FlashAttention (`CubeDim::new_1d(256)`, 2 Q tokens/plane, `BC = 4`).
/// Cooperatively loads and dequantizes `4` K/V rows into shared memory (`8–16 KiB` LDS -> 4 WGs/CU)
/// so `8` (Wave64) or `16` (Wave32) Q tokens reuse every KV block without redundant dequantization.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn flash_attention_prefill_tiled_kernel(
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
pub(super) fn flash_attention_prefill_tiled_narrow_kernel(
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
