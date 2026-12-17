use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use half::f16;

use crate::backend::{GpuBuffer, UmaDevice};
use crate::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};

const MAX_PLANES: usize = 32;

#[cube]
fn read_kv_pair(
    cache: &[u32],
    row_base: usize,
    d_even: usize,
    q8_off: usize,
    in_sub_w: usize,
    shift_bits: u32,
    #[comptime] kv_q8: bool,
) -> Vector<f32, Const<2>> {
    let mut out = Vector::<f32, Const<2>>::empty();
    if kv_q8 {
        let sc = unpack_f16_lo(cache[row_base + q8_off]);
        let w = cache[row_base + q8_off + 1usize + in_sub_w];
        out.insert(0usize, sc * sign_extend_i8(w >> shift_bits));
        out.insert(1usize, sc * sign_extend_i8(w >> (shift_bits + 8u32)));
        out
    } else {
        let w = cache[row_base + d_even / 2usize];
        out.insert(0usize, unpack_f16_lo(w));
        out.insert(1usize, unpack_f16_hi(w));
        out
    }
}

#[cube]
fn read_kv_vec4(
    cache: &[u32],
    row_base: usize,
    d_base: usize,
    q8_off: usize,
    in_sub_w: usize,
    #[comptime] kv_q8: bool,
) -> Vector<f32, Const<4>> {
    let mut out = Vector::<f32, Const<4>>::empty();
    if kv_q8 {
        let sc = unpack_f16_lo(cache[row_base + q8_off]);
        let w = cache[row_base + q8_off + 1usize + in_sub_w];
        out.insert(0usize, sign_extend_i8(w));
        out.insert(1usize, sign_extend_i8(w >> 8u32));
        out.insert(2usize, sign_extend_i8(w >> 16u32));
        out.insert(3usize, sign_extend_i8(w >> 24u32));
        out * Vector::new(sc)
    } else {
        let wa = cache[row_base + d_base / 2usize];
        let wb = cache[row_base + d_base / 2usize + 1usize];
        out.insert(0usize, unpack_f16_lo(wa));
        out.insert(1usize, unpack_f16_hi(wa));
        out.insert(2usize, unpack_f16_lo(wb));
        out.insert(3usize, unpack_f16_hi(wb));
        out
    }
}

#[cube]
fn cube_dot_reduce(local_dot: f32, sh_planes: &mut Shared<[f32]>, n_planes: usize) -> f32 {
    let p_sum = plane_sum(local_dot);
    if UNIT_POS_PLANE == 0u32 {
        sh_planes[PLANE_POS as usize] = p_sum;
    }
    sync_cube();
    let mut dot = 0.0f32;
    for p in 0..n_planes {
        dot += sh_planes[p];
    }
    sync_cube();
    dot
}

/// Configuration for FlashAttention variants (custom scale, SWA window, per-head attention sinks).
#[derive(Clone, Copy)]
pub struct AttnConfig<'a> {
    pub scale: f32,
    /// `0` = full causal attention; `> 0` = sliding window over `[pos.saturating_sub(window - 1)..=pos]`.
    pub window_size: usize,
    /// Optional per-head learned sink logits `[n_heads]` added as `exp(sink)` to softmax denominator.
    pub sinks: Option<&'a GpuBuffer>,
}

impl<'a> AttnConfig<'a> {
    pub fn standard(head_dim: usize) -> Self {
        Self {
            scale: 1.0f32 / (head_dim as f32).sqrt(),
            window_size: 0,
            sinks: None,
        }
    }
}

#[cube]
fn read_kv_elem(cache: &[u32], row_base: usize, d: usize, #[comptime] kv_q8: bool) -> f32 {
    if !kv_q8 {
        let word = cache[row_base + d / 2usize];
        select(
            (d % 2usize) == 0usize,
            unpack_f16_lo(word),
            unpack_f16_hi(word),
        )
    } else {
        let sub = d / 32usize;
        let in_sub = d % 32usize;
        let sub_off = row_base + sub * 9usize;
        let scale = unpack_f16_lo(cache[sub_off]);
        let q_word = cache[sub_off + 1usize + in_sub / 4usize];
        let q8 = sign_extend_i8(q_word >> (((in_sub % 4usize) * 8usize) as u32));
        scale * q8
    }
}

/// Tiled hardware WMMA (`16x16x16` `f16 -> f32`) causal online-softmax prefill FlashAttention
/// supporting `F16` and `Q8_0` paged KV cache, sliding-window (`window_size`), attention sinks,
/// and `head_dim` in `{128, 256, 512}` on Wave32 `cmma` targets (`Br = 16, Bc = 32, CubeDim = 128`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
fn flash_attention_prefill_wmma_w32_kernel(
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
    let q_stride = comptime!(hd_c + 8usize);
    let n_slabs = comptime!(hd_c / 64usize);

    let mut sh_q = Shared::<[f16]>::new_slice(comptime!(16usize * (hd_c + 8usize)));
    // Reused as K[32 x 72] during Q@K^T and V^T[64 x 36] during P@V per 64-col slab.
    let mut sh_kv = Shared::<[f16]>::new_slice(64usize * 36usize);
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
            f16::new(0.0f32)
        };
        sh_o[idx] = 0.0f32;
    }
    if tid < 16usize {
        if has_sinks {
            sh_m[tid] = sinks[h];
            sh_l[tid] = 1.0f32;
        } else {
            sh_m[tid] = f32::new(-1.0e30_f32);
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
                let z = f16::new(0.0f32);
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
                sh_kv.slice(p * 16usize, 64usize * 36usize),
                72u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_s0, &c_s0);
            cmma::load(
                &mut b_mat,
                sh_kv.slice(16usize * 72usize + p * 16usize, 64usize * 36usize),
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
            let v0 = select(ok0, sh_s[s_row], f32::new(-1.0e30_f32));
            let v1 = select(ok1, sh_s[s_row + 1usize], f32::new(-1.0e30_f32));
            let v2 = select(ok2, sh_s[s_row + 2usize], f32::new(-1.0e30_f32));
            let v3 = select(ok3, sh_s[s_row + 3usize], f32::new(-1.0e30_f32));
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
                            sh_kv[(d_loc + wi * 4usize + bi) * 36usize + tk] =
                                f16::cast_from(sc * qv);
                        }
                    }
                } else {
                    let w_base = row_base + (slab * 64usize + d_loc) / 2usize;
                    #[unroll]
                    for wi in 0..8usize {
                        let word = v_cache[w_base + wi];
                        sh_kv[(d_loc + wi * 2usize) * 36usize + tk] =
                            f16::cast_from(unpack_f16_lo(word));
                        sh_kv[(d_loc + wi * 2usize + 1usize) * 36usize + tk] =
                            f16::cast_from(unpack_f16_hi(word));
                    }
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for ei in 0..16usize {
                    sh_kv[(d_loc + ei) * 36usize + tk] = z;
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
                    sh_kv.slice((p * 16usize) * 36usize + k_off, 64usize * 36usize),
                    36u32,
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

/// Tiled hardware CMMA (`8x8x8` `f16 -> f32`) causal online-softmax prefill FlashAttention
/// for Apple Silicon (`<= 32 KiB` threadgroup memory, `plane_dim == 32`, `Br = 16, Bc = 32, CubeDim = 128`).
/// Uses 32-col K/V slabs (`31,680 B` total shared memory at `head_dim = 256`) and supports `F16`/`Q8_0`,
/// sliding-window (`window_size`), attention sinks, and `head_dim` in `{64, 128, 256}`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
fn flash_attention_prefill_cmma8_w32_kernel(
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
            f16::new(0.0f32)
        };
        sh_o[idx] = 0.0f32;
    }
    if tid < 16usize {
        if has_sinks {
            sh_m[tid] = sinks[h];
            sh_l[tid] = 1.0f32;
        } else {
            sh_m[tid] = f32::new(-1.0e30_f32);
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
                let z = f16::new(0.0f32);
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
            sh_s[sr * 32usize + sc_col] = sh_tmp[tmp_base + idx] * scale;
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
            sh_s[sr * 32usize + sc_col] = sh_tmp[tmp_base + idx] * scale;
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
            let v0 = select(ok0, sh_s[s_row], f32::new(-1.0e30_f32));
            let v1 = select(ok1, sh_s[s_row + 1usize], f32::new(-1.0e30_f32));
            let v2 = select(ok2, sh_s[s_row + 2usize], f32::new(-1.0e30_f32));
            let v3 = select(ok3, sh_s[s_row + 3usize], f32::new(-1.0e30_f32));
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
                let z = f16::new(0.0f32);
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

/// Extended GQA Online-Softmax FlashAttention (`F16` / `Q8_0`, SWA, custom scale, attention sinks, `head_dim <= 512`).
#[cube(launch_unchecked)]
fn flash_attention_ex_kernel(
    q: &[f32],
    block_table: &[u32],
    seq_lens: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    bt_stride: u32,
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] batched_seqs: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let gqa_group = nh / nkv;
    let kv_h = h / gqa_group;
    let kv_len = if batched_seqs {
        seq_lens[b] as usize
    } else {
        (pos_start as usize) + b + 1usize
    };
    let bt_base = if batched_seqs {
        b * (bt_stride as usize)
    } else {
        usize::new(0i64)
    };
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };

    let q_base = (b * nh + h) * hd;
    let d1 = tid + cdim;
    let q0 = if tid < hd { q[q_base + tid] } else { 0.0f32 };
    let q1 = if d1 < hd { q[q_base + d1] } else { 0.0f32 };

    let mut sh_planes = Shared::<[f32]>::new_slice(MAX_PLANES);
    let n_planes = cdim / (PLANE_DIM as usize);
    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
    }
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    for t in t_start..kv_len {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[bt_base + blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let mut local_dot = 0.0f32;
        if tid < hd {
            local_dot += q0 * read_kv_elem(k_cache, row_base, tid, kv_q8);
        }
        if d1 < hd {
            local_dot += q1 * read_kv_elem(k_cache, row_base, d1, kv_q8);
        }
        let dot = cube_dot_reduce(local_dot, &mut sh_planes, n_planes);
        let score = dot * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        if tid < hd {
            let v0 = read_kv_elem(v_cache, row_base, tid, kv_q8);
            acc0 = acc0 * alpha + p * v0;
        }
        if d1 < hd {
            let v1 = read_kv_elem(v_cache, row_base, d1, kv_q8);
            acc1 = acc1 * alpha + p * v1;
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    if tid < hd {
        out[q_base + tid] = acc0 / l_i;
    }
    if d1 < hd {
        out[q_base + d1] = acc1 / l_i;
    }
}

/// Zero-barrier single-plane online-softmax FlashAttention supporting any `batch >= 1` (`words_per_lane` in `{1, 2}`):
/// Each lane owns 4 contiguous elements per word (aligned within `Q8_0` 32-elem sub-blocks),
/// holding `q` and `acc` in registers and reducing `dot` with a single subgroup `plane_sum`.
#[cube(launch_unchecked)]
fn flash_attention_plane_kernel(
    q: &[f32],
    block_table: &[u32],
    seq_lens: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    bt_stride: u32,
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] words_per_lane: u32,
    #[comptime] batched_seqs: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let gqa_group = nh / nkv;
    let kv_h = h / gqa_group;
    let kv_len = if batched_seqs {
        seq_lens[b] as usize
    } else {
        (pos_start as usize) + b + 1usize
    };
    let bt_base = if batched_seqs {
        b * (bt_stride as usize)
    } else {
        usize::new(0i64)
    };
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };

    let q_base = (b * nh + h) * hd;
    let pd = CUBE_DIM_X as usize;
    let d0 = lane * 4usize;
    let mut qv0 = Vector::<f32, Const<4>>::empty();
    qv0.insert(0usize, q[q_base + d0]);
    qv0.insert(1usize, q[q_base + d0 + 1usize]);
    qv0.insert(2usize, q[q_base + d0 + 2usize]);
    qv0.insert(3usize, q[q_base + d0 + 3usize]);

    let d1 = (lane + pd) * 4usize;
    let mut qv1 = Vector::<f32, Const<4>>::new(0.0f32);
    if words_per_lane >= 2u32 {
        qv1.insert(0usize, q[q_base + d1]);
        qv1.insert(1usize, q[q_base + d1 + 1usize]);
        qv1.insert(2usize, q[q_base + d1 + 2usize]);
        qv1.insert(3usize, q[q_base + d1 + 3usize]);
    }
    let d2 = (lane + pd * 2usize) * 4usize;
    let d3 = (lane + pd * 3usize) * 4usize;
    let mut qv2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut qv3 = Vector::<f32, Const<4>>::new(0.0f32);
    if words_per_lane == 4u32 {
        qv2.insert(0usize, q[q_base + d2]);
        qv2.insert(1usize, q[q_base + d2 + 1usize]);
        qv2.insert(2usize, q[q_base + d2 + 2usize]);
        qv2.insert(3usize, q[q_base + d2 + 3usize]);
        qv3.insert(0usize, q[q_base + d3]);
        qv3.insert(1usize, q[q_base + d3 + 1usize]);
        qv3.insert(2usize, q[q_base + d3 + 2usize]);
        qv3.insert(3usize, q[q_base + d3 + 3usize]);
    }

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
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

    for t in t_start..kv_len {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[bt_base + blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let kd0 = qv0 * read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
        let mut local_dot =
            kd0.extract(0usize) + kd0.extract(1usize) + kd0.extract(2usize) + kd0.extract(3usize);
        if words_per_lane >= 2u32 {
            let kd1 = qv1 * read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
            local_dot += kd1.extract(0usize)
                + kd1.extract(1usize)
                + kd1.extract(2usize)
                + kd1.extract(3usize);
        }
        if words_per_lane == 4u32 {
            let kd2 = qv2 * read_kv_vec4(k_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8);
            let kd3 = qv3 * read_kv_vec4(k_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8);
            local_dot += kd2.extract(0usize)
                + kd2.extract(1usize)
                + kd2.extract(2usize)
                + kd2.extract(3usize)
                + kd3.extract(0usize)
                + kd3.extract(1usize)
                + kd3.extract(2usize)
                + kd3.extract(3usize);
        }

        let score = plane_sum(local_dot) * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);
        let va = Vector::new(alpha);
        let vp = Vector::new(p);

        acc0 = fma(
            vp,
            read_kv_vec4(v_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8),
            acc0 * va,
        );
        if words_per_lane >= 2u32 {
            acc1 = fma(
                vp,
                read_kv_vec4(v_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8),
                acc1 * va,
            );
        }
        if words_per_lane == 4u32 {
            acc2 = fma(
                vp,
                read_kv_vec4(v_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8),
                acc2 * va,
            );
            acc3 = fma(
                vp,
                read_kv_vec4(v_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8),
                acc3 * va,
            );
        }

        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    let inv_l = Vector::new(1.0f32 / l_i);
    let r0 = acc0 * inv_l;
    out[q_base + d0] = r0.extract(0usize);
    out[q_base + d0 + 1usize] = r0.extract(1usize);
    out[q_base + d0 + 2usize] = r0.extract(2usize);
    out[q_base + d0 + 3usize] = r0.extract(3usize);
    if words_per_lane >= 2u32 {
        let r1 = acc1 * inv_l;
        out[q_base + d1] = r1.extract(0usize);
        out[q_base + d1 + 1usize] = r1.extract(1usize);
        out[q_base + d1 + 2usize] = r1.extract(2usize);
        out[q_base + d1 + 3usize] = r1.extract(3usize);
    }
    if words_per_lane == 4u32 {
        let r2 = acc2 * inv_l;
        let r3 = acc3 * inv_l;
        out[q_base + d2] = r2.extract(0usize);
        out[q_base + d2 + 1usize] = r2.extract(1usize);
        out[q_base + d2 + 2usize] = r2.extract(2usize);
        out[q_base + d2 + 3usize] = r2.extract(3usize);
        out[q_base + d3] = r3.extract(0usize);
        out[q_base + d3 + 1usize] = r3.extract(1usize);
        out[q_base + d3 + 2usize] = r3.extract(2usize);
        out[q_base + d3 + 3usize] = r3.extract(3usize);
    }
}

#[cube]
fn write_q8_1_vec4(
    out_qs: &mut [u32],
    out_scales: &mut [f32],
    elem_off: usize,
    lane: usize,
    v: Vector<f32, Const<4>>,
) {
    let mut m = f32::max(
        f32::max(f32::abs(v.extract(0usize)), f32::abs(v.extract(1usize))),
        f32::max(f32::abs(v.extract(2usize)), f32::abs(v.extract(3usize))),
    );
    m = f32::max(m, plane_shuffle_xor(m, 1u32));
    m = f32::max(m, plane_shuffle_xor(m, 2u32));
    m = f32::max(m, plane_shuffle_xor(m, 4u32));

    let d = m / 127.0f32;
    let inv_d = select(m > 0.0f32, 127.0f32 / m, 0.0f32);
    if (lane % 8usize) == 0usize {
        out_scales[elem_off / 32usize] = d;
    }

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
    out_qs[elem_off / 4usize] = packed;
}

/// Zero-barrier single-plane online-softmax FlashAttention for `batch == 1` emitting `Q8_1` directly.
#[cube(launch_unchecked)]
fn flash_attention_plane_q8_1_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    out_qs: &mut [u32],
    out_scales: &mut [f32],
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
    #[comptime] words_per_lane: u32,
) {
    let h = CUBE_POS_X as usize;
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

    let q_base = h * hd;
    let pd = CUBE_DIM_X as usize;
    let d0 = lane * 4usize;
    let mut qv0 = Vector::<f32, Const<4>>::empty();
    qv0.insert(0usize, q[q_base + d0]);
    qv0.insert(1usize, q[q_base + d0 + 1usize]);
    qv0.insert(2usize, q[q_base + d0 + 2usize]);
    qv0.insert(3usize, q[q_base + d0 + 3usize]);

    let d1 = (lane + pd) * 4usize;
    let mut qv1 = Vector::<f32, Const<4>>::new(0.0f32);
    if words_per_lane >= 2u32 {
        qv1.insert(0usize, q[q_base + d1]);
        qv1.insert(1usize, q[q_base + d1 + 1usize]);
        qv1.insert(2usize, q[q_base + d1 + 2usize]);
        qv1.insert(3usize, q[q_base + d1 + 3usize]);
    }
    let d2 = (lane + pd * 2usize) * 4usize;
    let d3 = (lane + pd * 3usize) * 4usize;
    let mut qv2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut qv3 = Vector::<f32, Const<4>>::new(0.0f32);
    if words_per_lane == 4u32 {
        qv2.insert(0usize, q[q_base + d2]);
        qv2.insert(1usize, q[q_base + d2 + 1usize]);
        qv2.insert(2usize, q[q_base + d2 + 2usize]);
        qv2.insert(3usize, q[q_base + d2 + 3usize]);
        qv3.insert(0usize, q[q_base + d3]);
        qv3.insert(1usize, q[q_base + d3 + 1usize]);
        qv3.insert(2usize, q[q_base + d3 + 2usize]);
        qv3.insert(3usize, q[q_base + d3 + 3usize]);
    }

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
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

    for t in t_start..kv_len {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let kd0 = qv0 * read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
        let mut local_dot =
            kd0.extract(0usize) + kd0.extract(1usize) + kd0.extract(2usize) + kd0.extract(3usize);
        if words_per_lane >= 2u32 {
            let kd1 = qv1 * read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
            local_dot += kd1.extract(0usize)
                + kd1.extract(1usize)
                + kd1.extract(2usize)
                + kd1.extract(3usize);
        }
        if words_per_lane == 4u32 {
            let kd2 = qv2 * read_kv_vec4(k_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8);
            let kd3 = qv3 * read_kv_vec4(k_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8);
            local_dot += kd2.extract(0usize)
                + kd2.extract(1usize)
                + kd2.extract(2usize)
                + kd2.extract(3usize)
                + kd3.extract(0usize)
                + kd3.extract(1usize)
                + kd3.extract(2usize)
                + kd3.extract(3usize);
        }

        let score = plane_sum(local_dot) * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);
        let va = Vector::new(alpha);
        let vp = Vector::new(p);

        acc0 = fma(
            vp,
            read_kv_vec4(v_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8),
            acc0 * va,
        );
        if words_per_lane >= 2u32 {
            acc1 = fma(
                vp,
                read_kv_vec4(v_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8),
                acc1 * va,
            );
        }
        if words_per_lane == 4u32 {
            acc2 = fma(
                vp,
                read_kv_vec4(v_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8),
                acc2 * va,
            );
            acc3 = fma(
                vp,
                read_kv_vec4(v_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8),
                acc3 * va,
            );
        }

        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    let inv_l = Vector::new(1.0f32 / l_i);
    write_q8_1_vec4(out_qs, out_scales, q_base + d0, lane, acc0 * inv_l);
    if words_per_lane >= 2u32 {
        write_q8_1_vec4(out_qs, out_scales, q_base + d1, lane, acc1 * inv_l);
    }
    if words_per_lane == 4u32 {
        write_q8_1_vec4(out_qs, out_scales, q_base + d2, lane, acc2 * inv_l);
        write_q8_1_vec4(out_qs, out_scales, q_base + d3, lane, acc3 * inv_l);
    }
}

#[cube]
fn load_sh_vec4(buf: &[f32], off: usize) -> Vector<f32, Const<4>> {
    let mut v = Vector::<f32, Const<4>>::empty();
    v.insert(0usize, buf[off]);
    v.insert(1usize, buf[off + 1usize]);
    v.insert(2usize, buf[off + 2usize]);
    v.insert(3usize, buf[off + 3usize]);
    v
}

#[cube]
fn write_out_vec4(out: &mut [f32], off: usize, v: Vector<f32, Const<4>>) {
    out[off] = v.extract(0usize);
    out[off + 1usize] = v.extract(1usize);
    out[off + 2usize] = v.extract(2usize);
    out[off + 3usize] = v.extract(3usize);
}

#[cube]
fn store_sh_vec4(buf: &mut [f32], off: usize, v: Vector<f32, Const<4>>) {
    buf[off] = v.extract(0usize);
    buf[off + 1usize] = v.extract(1usize);
    buf[off + 2usize] = v.extract(2usize);
    buf[off + 3usize] = v.extract(3usize);
}

#[cube]
fn vec4_dot(a: Vector<f32, Const<4>>, b: Vector<f32, Const<4>>) -> f32 {
    let prod = a * b;
    prod.extract(0usize) + prod.extract(1usize) + prod.extract(2usize) + prod.extract(3usize)
}

/// Q-tiled Multi-Plane Prefill FlashAttention (`CubeDim::new_1d(256)`, 2 Q tokens/plane, `BC = 4`).
/// Cooperatively loads and dequantizes `4` K/V rows into shared memory (`8–16 KiB` LDS -> 4 WGs/CU)
/// so `8` (Wave64) or `16` (Wave32) Q tokens reuse every KV block without redundant dequantization.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn flash_attention_prefill_tiled_kernel(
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

    let mut m_a = f32::new(-1.0e30_f32);
    let mut l_a = f32::new(0.0f32);
    let mut m_b = f32::new(-1.0e30_f32);
    let mut l_b = f32::new(0.0f32);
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

/// Pass 1 of Split-KV FlashDecoding (`batch == 1`): computes partial `(acc, m_s, l_s)` per KV slice.
#[cube(launch_unchecked)]
fn flash_attention_split_kv_kernel(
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
    #[comptime] words_per_lane: u32,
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

    let q_base = h * hd;
    let pd = CUBE_DIM_X as usize;
    let d0 = lane * 4usize;
    let mut qv0 = Vector::<f32, Const<4>>::empty();
    qv0.insert(0usize, q[q_base + d0]);
    qv0.insert(1usize, q[q_base + d0 + 1usize]);
    qv0.insert(2usize, q[q_base + d0 + 2usize]);
    qv0.insert(3usize, q[q_base + d0 + 3usize]);

    let d1 = (lane + pd) * 4usize;
    let mut qv1 = Vector::<f32, Const<4>>::new(0.0f32);
    if words_per_lane >= 2u32 {
        qv1.insert(0usize, q[q_base + d1]);
        qv1.insert(1usize, q[q_base + d1 + 1usize]);
        qv1.insert(2usize, q[q_base + d1 + 2usize]);
        qv1.insert(3usize, q[q_base + d1 + 3usize]);
    }
    let d2 = (lane + pd * 2usize) * 4usize;
    let d3 = (lane + pd * 3usize) * 4usize;
    let mut qv2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut qv3 = Vector::<f32, Const<4>>::new(0.0f32);
    if words_per_lane == 4u32 {
        qv2.insert(0usize, q[q_base + d2]);
        qv2.insert(1usize, q[q_base + d2 + 1usize]);
        qv2.insert(2usize, q[q_base + d2 + 2usize]);
        qv2.insert(3usize, q[q_base + d2 + 3usize]);
        qv3.insert(0usize, q[q_base + d3]);
        qv3.insert(1usize, q[q_base + d3 + 1usize]);
        qv3.insert(2usize, q[q_base + d3 + 2usize]);
        qv3.insert(3usize, q[q_base + d3 + 3usize]);
    }

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks && split_id == 0usize {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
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

    if s_start < s_end {
        for t in s_start..s_end {
            let blk_idx = t / (block_size as usize);
            let slot = t % (block_size as usize);
            let phys_blk = block_table[blk_idx] as usize;
            let row_base = ((phys_blk * (block_size as usize) + slot) * nkv + kv_h)
                * (row_stride_u32 as usize);

            let kd0 = qv0 * read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
            let mut local_dot = kd0.extract(0usize)
                + kd0.extract(1usize)
                + kd0.extract(2usize)
                + kd0.extract(3usize);
            if words_per_lane >= 2u32 {
                let kd1 = qv1 * read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
                local_dot += kd1.extract(0usize)
                    + kd1.extract(1usize)
                    + kd1.extract(2usize)
                    + kd1.extract(3usize);
            }
            if words_per_lane == 4u32 {
                let kd2 = qv2 * read_kv_vec4(k_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8);
                let kd3 = qv3 * read_kv_vec4(k_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8);
                local_dot += kd2.extract(0usize)
                    + kd2.extract(1usize)
                    + kd2.extract(2usize)
                    + kd2.extract(3usize)
                    + kd3.extract(0usize)
                    + kd3.extract(1usize)
                    + kd3.extract(2usize)
                    + kd3.extract(3usize);
            }

            let score = plane_sum(local_dot) * scale;
            let m_new = f32::max(m_i, score);
            let alpha = f32::exp(m_i - m_new);
            let p = f32::exp(score - m_new);
            let va = Vector::new(alpha);
            let vp = Vector::new(p);

            acc0 = fma(
                vp,
                read_kv_vec4(v_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8),
                acc0 * va,
            );
            if words_per_lane >= 2u32 {
                acc1 = fma(
                    vp,
                    read_kv_vec4(v_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8),
                    acc1 * va,
                );
            }
            if words_per_lane == 4u32 {
                acc2 = fma(
                    vp,
                    read_kv_vec4(v_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8),
                    acc2 * va,
                );
                acc3 = fma(
                    vp,
                    read_kv_vec4(v_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8),
                    acc3 * va,
                );
            }
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
    }

    let split_stride = hd + 2usize;
    let slot_base = (h * split_kv_u + split_id) * split_stride;
    split_buf[slot_base + d0] = acc0.extract(0usize);
    split_buf[slot_base + d0 + 1usize] = acc0.extract(1usize);
    split_buf[slot_base + d0 + 2usize] = acc0.extract(2usize);
    split_buf[slot_base + d0 + 3usize] = acc0.extract(3usize);
    if words_per_lane >= 2u32 {
        split_buf[slot_base + d1] = acc1.extract(0usize);
        split_buf[slot_base + d1 + 1usize] = acc1.extract(1usize);
        split_buf[slot_base + d1 + 2usize] = acc1.extract(2usize);
        split_buf[slot_base + d1 + 3usize] = acc1.extract(3usize);
    }
    if words_per_lane == 4u32 {
        split_buf[slot_base + d2] = acc2.extract(0usize);
        split_buf[slot_base + d2 + 1usize] = acc2.extract(1usize);
        split_buf[slot_base + d2 + 2usize] = acc2.extract(2usize);
        split_buf[slot_base + d2 + 3usize] = acc2.extract(3usize);
        split_buf[slot_base + d3] = acc3.extract(0usize);
        split_buf[slot_base + d3 + 1usize] = acc3.extract(1usize);
        split_buf[slot_base + d3 + 2usize] = acc3.extract(2usize);
        split_buf[slot_base + d3 + 3usize] = acc3.extract(3usize);
    }
    if lane == 0usize {
        split_buf[slot_base + hd] = m_i;
        split_buf[slot_base + hd + 1usize] = l_i;
    }
}

/// Pass 2 of Split-KV FlashDecoding: merges the `split_kv` partial split states with exact log-sum-exp rescaling.
#[cube(launch_unchecked)]
fn flash_attention_split_reduce_kernel(
    split_buf: &[f32],
    out: &mut [f32],
    n_heads: u32,
    head_dim: u32,
    #[comptime] words_per_lane: u32,
    #[comptime] split_kv: u32,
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

    let mut m_global = f32::new(-1.0e30_f32);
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
        let w_s = select(ls > 0.0f32, f32::exp(ms - m_global), 0.0f32);
        l_global += w_s * ls;
        let vw = Vector::new(w_s);
        let mut a0 = Vector::<f32, Const<4>>::empty();
        a0.insert(0usize, split_buf[slot_base + d0]);
        a0.insert(1usize, split_buf[slot_base + d0 + 1usize]);
        a0.insert(2usize, split_buf[slot_base + d0 + 2usize]);
        a0.insert(3usize, split_buf[slot_base + d0 + 3usize]);
        o0 = fma(vw, a0, o0);
        if words_per_lane >= 2u32 {
            let mut a1 = Vector::<f32, Const<4>>::empty();
            a1.insert(0usize, split_buf[slot_base + d1]);
            a1.insert(1usize, split_buf[slot_base + d1 + 1usize]);
            a1.insert(2usize, split_buf[slot_base + d1 + 2usize]);
            a1.insert(3usize, split_buf[slot_base + d1 + 3usize]);
            o1 = fma(vw, a1, o1);
        }
        if words_per_lane == 4u32 {
            let mut a2 = Vector::<f32, Const<4>>::empty();
            a2.insert(0usize, split_buf[slot_base + d2]);
            a2.insert(1usize, split_buf[slot_base + d2 + 1usize]);
            a2.insert(2usize, split_buf[slot_base + d2 + 2usize]);
            a2.insert(3usize, split_buf[slot_base + d2 + 3usize]);
            o2 = fma(vw, a2, o2);
            let mut a3 = Vector::<f32, Const<4>>::empty();
            a3.insert(0usize, split_buf[slot_base + d3]);
            a3.insert(1usize, split_buf[slot_base + d3 + 1usize]);
            a3.insert(2usize, split_buf[slot_base + d3 + 2usize]);
            a3.insert(3usize, split_buf[slot_base + d3 + 3usize]);
            o3 = fma(vw, a3, o3);
        }
    }

    let inv_l = Vector::new(select(l_global > 0.0f32, 1.0f32 / l_global, 0.0f32));
    let r0 = o0 * inv_l;
    let out_base = bh * hd;
    out[out_base + d0] = r0.extract(0usize);
    out[out_base + d0 + 1usize] = r0.extract(1usize);
    out[out_base + d0 + 2usize] = r0.extract(2usize);
    out[out_base + d0 + 3usize] = r0.extract(3usize);
    if words_per_lane >= 2u32 {
        let r1 = o1 * inv_l;
        out[out_base + d1] = r1.extract(0usize);
        out[out_base + d1 + 1usize] = r1.extract(1usize);
        out[out_base + d1 + 2usize] = r1.extract(2usize);
        out[out_base + d1 + 3usize] = r1.extract(3usize);
    }
    if words_per_lane == 4u32 {
        let r2 = o2 * inv_l;
        let r3 = o3 * inv_l;
        out[out_base + d2] = r2.extract(0usize);
        out[out_base + d2 + 1usize] = r2.extract(1usize);
        out[out_base + d2 + 2usize] = r2.extract(2usize);
        out[out_base + d2 + 3usize] = r2.extract(3usize);
        out[out_base + d3] = r3.extract(0usize);
        out[out_base + d3 + 1usize] = r3.extract(1usize);
        out[out_base + d3 + 2usize] = r3.extract(2usize);
        out[out_base + d3 + 3usize] = r3.extract(3usize);
    }
}

/// 4-head GQA Split-KV Flash-Decoding (`words_per_lane <= 4`, i.e., `head_dim <= 512` on Wave32):
/// loads K and V once per KV row and shares them across 4 query heads (4x DRAM KV BW reduction).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
fn flash_attention_split_kv_gqa4_kernel(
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
    #[comptime] words_per_lane: u32,
    #[comptime] split_kv: u32,
) {
    let n_splits = split_kv as usize;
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
    let chunk = total_len.div_ceil(n_splits);
    let s_start = t_start + split_id * chunk;
    let s_end_raw = s_start + chunk;
    let s_end = select(s_end_raw < kv_len, s_end_raw, kv_len);

    let pd = CUBE_DIM_X as usize;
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

    let mut m0 = f32::new(-1.0e30_f32);
    let mut l0 = f32::new(0.0f32);
    let mut m1 = f32::new(-1.0e30_f32);
    let mut l1 = f32::new(0.0f32);
    let mut m2 = f32::new(-1.0e30_f32);
    let mut l2 = f32::new(0.0f32);
    let mut m3 = f32::new(-1.0e30_f32);
    let mut l3 = f32::new(0.0f32);
    if has_sinks && split_id == 0usize {
        m0 = sinks[h0];
        l0 = f32::new(1.0f32);
        m1 = sinks[h1];
        l1 = f32::new(1.0f32);
        m2 = sinks[h2];
        l2 = f32::new(1.0f32);
        m3 = sinks[h3];
        l3 = f32::new(1.0f32);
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

    if s_start < s_end {
        for t in s_start..s_end {
            let blk_idx = t / (block_size as usize);
            let slot = t % (block_size as usize);
            let phys_blk = block_table[blk_idx] as usize;
            let row_base = ((phys_blk * (block_size as usize) + slot) * nkv + kv_h)
                * (row_stride_u32 as usize);

            let k0 = read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
            let mut dot0 = vec4_dot(q0_0, k0);
            let mut dot1 = vec4_dot(q1_0, k0);
            let mut dot2 = vec4_dot(q2_0, k0);
            let mut dot3 = vec4_dot(q3_0, k0);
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

            let sc0 = plane_sum(dot0) * scale;
            let sc1 = plane_sum(dot1) * scale;
            let sc2 = plane_sum(dot2) * scale;
            let sc3 = plane_sum(dot3) * scale;

            let m0n = f32::max(m0, sc0);
            let al0 = f32::exp(m0 - m0n);
            let p0 = f32::exp(sc0 - m0n);
            let va0 = Vector::new(al0);
            let vp0 = Vector::new(p0);

            let m1n = f32::max(m1, sc1);
            let al1 = f32::exp(m1 - m1n);
            let p1 = f32::exp(sc1 - m1n);
            let va1 = Vector::new(al1);
            let vp1 = Vector::new(p1);

            let m2n = f32::max(m2, sc2);
            let al2 = f32::exp(m2 - m2n);
            let p2 = f32::exp(sc2 - m2n);
            let va2 = Vector::new(al2);
            let vp2 = Vector::new(p2);

            let m3n = f32::max(m3, sc3);
            let al3 = f32::exp(m3 - m3n);
            let p3 = f32::exp(sc3 - m3n);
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
            m0 = m0n;
            l1 = l1 * al1 + p1;
            m1 = m1n;
            l2 = l2 * al2 + p2;
            m2 = m2n;
            l3 = l3 * al3 + p3;
            m3 = m3n;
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

/// Pass 1 of Split-KV FlashDecoding (`batch == 1`) pairing 2 GQA heads sharing one `kv_h`.
#[cube(launch_unchecked)]
fn flash_attention_split_kv_pair_kernel(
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
    #[comptime] words_per_lane: u32,
    #[comptime] split_kv: u32,
) {
    let split_kv_u = comptime!(split_kv as usize);
    let h0 = (CUBE_POS_X as usize) * 2usize;
    let h1 = h0 + 1usize;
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

    let qa_base = h0 * hd;
    let qb_base = h1 * hd;
    let pd = CUBE_DIM_X as usize;
    let d0 = lane * 4usize;
    let mut qva0 = Vector::<f32, Const<4>>::empty();
    qva0.insert(0usize, q[qa_base + d0]);
    qva0.insert(1usize, q[qa_base + d0 + 1usize]);
    qva0.insert(2usize, q[qa_base + d0 + 2usize]);
    qva0.insert(3usize, q[qa_base + d0 + 3usize]);
    let mut qvb0 = Vector::<f32, Const<4>>::empty();
    qvb0.insert(0usize, q[qb_base + d0]);
    qvb0.insert(1usize, q[qb_base + d0 + 1usize]);
    qvb0.insert(2usize, q[qb_base + d0 + 2usize]);
    qvb0.insert(3usize, q[qb_base + d0 + 3usize]);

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
        qva1.insert(0usize, q[qa_base + d1]);
        qva1.insert(1usize, q[qa_base + d1 + 1usize]);
        qva1.insert(2usize, q[qa_base + d1 + 2usize]);
        qva1.insert(3usize, q[qa_base + d1 + 3usize]);
        qvb1.insert(0usize, q[qb_base + d1]);
        qvb1.insert(1usize, q[qb_base + d1 + 1usize]);
        qvb1.insert(2usize, q[qb_base + d1 + 2usize]);
        qvb1.insert(3usize, q[qb_base + d1 + 3usize]);
    }
    if words_per_lane == 4u32 {
        qva2.insert(0usize, q[qa_base + d2]);
        qva2.insert(1usize, q[qa_base + d2 + 1usize]);
        qva2.insert(2usize, q[qa_base + d2 + 2usize]);
        qva2.insert(3usize, q[qa_base + d2 + 3usize]);
        qvb2.insert(0usize, q[qb_base + d2]);
        qvb2.insert(1usize, q[qb_base + d2 + 1usize]);
        qvb2.insert(2usize, q[qb_base + d2 + 2usize]);
        qvb2.insert(3usize, q[qb_base + d2 + 3usize]);
        qva3.insert(0usize, q[qa_base + d3]);
        qva3.insert(1usize, q[qa_base + d3 + 1usize]);
        qva3.insert(2usize, q[qa_base + d3 + 2usize]);
        qva3.insert(3usize, q[qa_base + d3 + 3usize]);
        qvb3.insert(0usize, q[qb_base + d3]);
        qvb3.insert(1usize, q[qb_base + d3 + 1usize]);
        qvb3.insert(2usize, q[qb_base + d3 + 2usize]);
        qvb3.insert(3usize, q[qb_base + d3 + 3usize]);
    }

    let mut ma = f32::new(-1.0e30_f32);
    let mut la = f32::new(0.0f32);
    let mut mb = f32::new(-1.0e30_f32);
    let mut lb = f32::new(0.0f32);
    if has_sinks && split_id == 0usize {
        ma = sinks[h0];
        la = f32::new(1.0f32);
        mb = sinks[h1];
        lb = f32::new(1.0f32);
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

    if s_start < s_end {
        for t in s_start..s_end {
            let blk_idx = t / (block_size as usize);
            let slot = t % (block_size as usize);
            let phys_blk = block_table[blk_idx] as usize;
            let row_base = ((phys_blk * (block_size as usize) + slot) * nkv + kv_h)
                * (row_stride_u32 as usize);

            let k0 = read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
            let kda0 = qva0 * k0;
            let kdb0 = qvb0 * k0;
            let mut dot_a = kda0.extract(0usize)
                + kda0.extract(1usize)
                + kda0.extract(2usize)
                + kda0.extract(3usize);
            let mut dot_b = kdb0.extract(0usize)
                + kdb0.extract(1usize)
                + kdb0.extract(2usize)
                + kdb0.extract(3usize);
            if words_per_lane >= 2u32 {
                let k1 = read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
                let kda1 = qva1 * k1;
                let kdb1 = qvb1 * k1;
                dot_a += kda1.extract(0usize)
                    + kda1.extract(1usize)
                    + kda1.extract(2usize)
                    + kda1.extract(3usize);
                dot_b += kdb1.extract(0usize)
                    + kdb1.extract(1usize)
                    + kdb1.extract(2usize)
                    + kdb1.extract(3usize);
            }
            if words_per_lane == 4u32 {
                let k2 = read_kv_vec4(k_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8);
                let k3 = read_kv_vec4(k_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8);
                let kda2 = qva2 * k2;
                let kda3 = qva3 * k3;
                let kdb2 = qvb2 * k2;
                let kdb3 = qvb3 * k3;
                dot_a += kda2.extract(0usize)
                    + kda2.extract(1usize)
                    + kda2.extract(2usize)
                    + kda2.extract(3usize)
                    + kda3.extract(0usize)
                    + kda3.extract(1usize)
                    + kda3.extract(2usize)
                    + kda3.extract(3usize);
                dot_b += kdb2.extract(0usize)
                    + kdb2.extract(1usize)
                    + kdb2.extract(2usize)
                    + kdb2.extract(3usize)
                    + kdb3.extract(0usize)
                    + kdb3.extract(1usize)
                    + kdb3.extract(2usize)
                    + kdb3.extract(3usize);
            }

            let score_a = plane_sum(dot_a) * scale;
            let score_b = plane_sum(dot_b) * scale;

            let ma_new = f32::max(ma, score_a);
            let alpha_a = f32::exp(ma - ma_new);
            let p_a = f32::exp(score_a - ma_new);
            let vaa = Vector::new(alpha_a);
            let vpa = Vector::new(p_a);

            let mb_new = f32::max(mb, score_b);
            let alpha_b = f32::exp(mb - mb_new);
            let p_b = f32::exp(score_b - mb_new);
            let vab = Vector::new(alpha_b);
            let vpb = Vector::new(p_b);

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
            la = la * alpha_a + p_a;
            ma = ma_new;
            lb = lb * alpha_b + p_b;
            mb = mb_new;
        }
    }

    let split_stride = hd + 2usize;
    let slot_a = (h0 * split_kv_u + split_id) * split_stride;
    split_buf[slot_a + d0] = acca0.extract(0usize);
    split_buf[slot_a + d0 + 1usize] = acca0.extract(1usize);
    split_buf[slot_a + d0 + 2usize] = acca0.extract(2usize);
    split_buf[slot_a + d0 + 3usize] = acca0.extract(3usize);
    let slot_b = (h1 * split_kv_u + split_id) * split_stride;
    split_buf[slot_b + d0] = accb0.extract(0usize);
    split_buf[slot_b + d0 + 1usize] = accb0.extract(1usize);
    split_buf[slot_b + d0 + 2usize] = accb0.extract(2usize);
    split_buf[slot_b + d0 + 3usize] = accb0.extract(3usize);
    if words_per_lane >= 2u32 {
        split_buf[slot_a + d1] = acca1.extract(0usize);
        split_buf[slot_a + d1 + 1usize] = acca1.extract(1usize);
        split_buf[slot_a + d1 + 2usize] = acca1.extract(2usize);
        split_buf[slot_a + d1 + 3usize] = acca1.extract(3usize);
        split_buf[slot_b + d1] = accb1.extract(0usize);
        split_buf[slot_b + d1 + 1usize] = accb1.extract(1usize);
        split_buf[slot_b + d1 + 2usize] = accb1.extract(2usize);
        split_buf[slot_b + d1 + 3usize] = accb1.extract(3usize);
    }
    if words_per_lane == 4u32 {
        split_buf[slot_a + d2] = acca2.extract(0usize);
        split_buf[slot_a + d2 + 1usize] = acca2.extract(1usize);
        split_buf[slot_a + d2 + 2usize] = acca2.extract(2usize);
        split_buf[slot_a + d2 + 3usize] = acca2.extract(3usize);
        split_buf[slot_b + d2] = accb2.extract(0usize);
        split_buf[slot_b + d2 + 1usize] = accb2.extract(1usize);
        split_buf[slot_b + d2 + 2usize] = accb2.extract(2usize);
        split_buf[slot_b + d2 + 3usize] = accb2.extract(3usize);
        split_buf[slot_a + d3] = acca3.extract(0usize);
        split_buf[slot_a + d3 + 1usize] = acca3.extract(1usize);
        split_buf[slot_a + d3 + 2usize] = acca3.extract(2usize);
        split_buf[slot_a + d3 + 3usize] = acca3.extract(3usize);
        split_buf[slot_b + d3] = accb3.extract(0usize);
        split_buf[slot_b + d3 + 1usize] = accb3.extract(1usize);
        split_buf[slot_b + d3 + 2usize] = accb3.extract(2usize);
        split_buf[slot_b + d3 + 3usize] = accb3.extract(3usize);
    }
    if lane == 0usize {
        split_buf[slot_a + hd] = ma;
        split_buf[slot_a + hd + 1usize] = la;
        split_buf[slot_b + hd] = mb;
        split_buf[slot_b + hd + 1usize] = lb;
    }
}

/// Pass 2 of Split-KV FlashDecoding emitting quantized `Q8_1` directly into `(out_qs, out_scales)`.
#[cube(launch_unchecked)]
fn flash_attention_split_reduce_q8_1_kernel(
    split_buf: &[f32],
    out_qs: &mut [u32],
    out_scales: &mut [f32],
    head_dim: u32,
    #[comptime] words_per_lane: u32,
    #[comptime] split_kv: u32,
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

    let mut m_global = f32::new(-1.0e30_f32);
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
        let w_s = select(ls > 0.0f32, f32::exp(ms - m_global), 0.0f32);
        l_global += w_s * ls;
        let vw = Vector::new(w_s);
        let mut a0 = Vector::<f32, Const<4>>::empty();
        a0.insert(0usize, split_buf[slot_base + d0]);
        a0.insert(1usize, split_buf[slot_base + d0 + 1usize]);
        a0.insert(2usize, split_buf[slot_base + d0 + 2usize]);
        a0.insert(3usize, split_buf[slot_base + d0 + 3usize]);
        o0 = fma(vw, a0, o0);
        if words_per_lane >= 2u32 {
            let mut a1 = Vector::<f32, Const<4>>::empty();
            a1.insert(0usize, split_buf[slot_base + d1]);
            a1.insert(1usize, split_buf[slot_base + d1 + 1usize]);
            a1.insert(2usize, split_buf[slot_base + d1 + 2usize]);
            a1.insert(3usize, split_buf[slot_base + d1 + 3usize]);
            o1 = fma(vw, a1, o1);
        }
        if words_per_lane == 4u32 {
            let mut a2 = Vector::<f32, Const<4>>::empty();
            a2.insert(0usize, split_buf[slot_base + d2]);
            a2.insert(1usize, split_buf[slot_base + d2 + 1usize]);
            a2.insert(2usize, split_buf[slot_base + d2 + 2usize]);
            a2.insert(3usize, split_buf[slot_base + d2 + 3usize]);
            o2 = fma(vw, a2, o2);
            let mut a3 = Vector::<f32, Const<4>>::empty();
            a3.insert(0usize, split_buf[slot_base + d3]);
            a3.insert(1usize, split_buf[slot_base + d3 + 1usize]);
            a3.insert(2usize, split_buf[slot_base + d3 + 2usize]);
            a3.insert(3usize, split_buf[slot_base + d3 + 3usize]);
            o3 = fma(vw, a3, o3);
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

/// DeepSeek V4.1 CSA2 attention combining local sliding-window raw KV cache (paged F16/Q8_0,
/// where `K == V` tied latent) and selected compressed F32 KV latent rows `[n_comp, kv_dim]`.
#[cube(launch_unchecked)]
fn csa2_flash_attention_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    comp_kv: &[f32],
    sel_comp_ids: &[u32],
    sel_comp_counts: &[u32],
    sinks: &[f32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    max_sel_comp: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let kv_len = (pos_start as usize) + b + 1usize;
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };
    let n_comp = sel_comp_counts[b] as usize;
    let comp_sel_base = b * (max_sel_comp as usize);

    let q_base = (b * nh + h) * hd;
    let d1 = tid + cdim;
    let q0 = if tid < hd { q[q_base + tid] } else { 0.0f32 };
    let q1 = if d1 < hd { q[q_base + d1] } else { 0.0f32 };

    let mut sh_planes = Shared::<[f32]>::new_slice(MAX_PLANES);
    let n_planes = cdim / (PLANE_DIM as usize);
    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
    }
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    // 1. Local raw sliding window (`K == V` tied)
    for t in t_start..kv_len {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base = (phys_blk * (block_size as usize) + slot) * (row_stride_u32 as usize);

        let k0 = if tid < hd {
            read_kv_elem(k_cache, row_base, tid, kv_q8)
        } else {
            0.0f32
        };
        let k1 = if d1 < hd {
            read_kv_elem(k_cache, row_base, d1, kv_q8)
        } else {
            0.0f32
        };
        let dot = cube_dot_reduce(q0 * k0 + q1 * k1, &mut sh_planes, n_planes);
        let score = dot * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);
        acc0 = acc0 * alpha + p * k0;
        acc1 = acc1 * alpha + p * k1;
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    // 2. Selected compressed KV latent rows (`comp_kv [c, hd]`, `K == V`)
    for s in 0..n_comp {
        let c_idx = sel_comp_ids[comp_sel_base + s] as usize;
        let c_off = c_idx * hd;
        let c0 = if tid < hd {
            comp_kv[c_off + tid]
        } else {
            0.0f32
        };
        let c1 = if d1 < hd { comp_kv[c_off + d1] } else { 0.0f32 };
        let dot = cube_dot_reduce(q0 * c0 + q1 * c1, &mut sh_planes, n_planes);
        let score = dot * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);
        acc0 = acc0 * alpha + p * c0;
        acc1 = acc1 * alpha + p * c1;
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    if tid < hd {
        out[q_base + tid] = select(l_i > 0.0f32, acc0 / l_i, 0.0f32);
    }
    if d1 < hd {
        out[q_base + d1] = select(l_i > 0.0f32, acc1 / l_i, 0.0f32);
    }
}

/// Wave32 single-plane & Split-KV DeepSeek-V4.1 CSA2 FlashAttention (`head_dim in {128, 256, 512}`).
/// Zero `sync_cube()` barriers: each 32-lane plane owns one query head (`d0..d3` vec4 registers),
/// computes both local raw KV (`K == V` tied) and selected compressed KV (`K == V` tied), and either
/// writes directly (`direct_out = true`) or emits partial `(acc, m, l)` to `split_buf`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn csa2_flash_attention_split_kv_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    comp_kv: &[f32],
    sel_comp_ids: &[u32],
    sel_comp_counts: &[u32],
    sinks: &[f32],
    out: &mut [f32],
    split_buf: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    max_sel_comp: u32,
    scale: f32,
    #[comptime] words_per_lane: u32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] split_kv: u32,
    #[comptime] direct_out: bool,
) {
    let n_splits = split_kv as usize;
    let h = CUBE_POS_X as usize;
    let split_id = CUBE_POS_Y as usize;
    let b = CUBE_POS_Z as usize;
    let lane = UNIT_POS_X as usize;
    let nh = n_heads as usize;
    let hd = head_dim as usize;
    let bs = block_size as usize;
    let rstride = row_stride_u32 as usize;

    let d0 = lane * 4usize;
    let d1 = (lane + 32usize) * 4usize;
    let d2 = (lane + 64usize) * 4usize;
    let d3 = (lane + 96usize) * 4usize;

    let q_base = (b * nh + h) * hd;
    let q0 = load_sh_vec4(q, q_base + d0);
    let q1 = if words_per_lane >= 2u32 {
        load_sh_vec4(q, q_base + d1)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };
    let q2 = if words_per_lane == 4u32 {
        load_sh_vec4(q, q_base + d2)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };
    let q3 = if words_per_lane == 4u32 {
        load_sh_vec4(q, q_base + d3)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };

    let kv_len = (pos_start as usize) + b + 1usize;
    let win = window_size as usize;
    let t_start = if win > 0usize && kv_len > win {
        kv_len - win
    } else {
        0usize
    };
    let local_len = kv_len - t_start;
    let n_comp = sel_comp_counts[b] as usize;
    let comp_sel_base = b * (max_sel_comp as usize);
    let total_len = local_len + n_comp;

    let chunk = total_len.div_ceil(n_splits);
    let idx_start = split_id * chunk;
    let idx_end_raw = idx_start + chunk;
    let idx_end = select(idx_end_raw < total_len, idx_end_raw, total_len);

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks && split_id == 0usize {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
    }
    let mut acc0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc3 = Vector::<f32, Const<4>>::new(0.0f32);

    let in_sub = (d0 % 32usize) / 4usize;
    let q8_off0 = (d0 / 32usize) * 9usize;
    let q8_off1 = (d1 / 32usize) * 9usize;
    let q8_off2 = (d2 / 32usize) * 9usize;
    let q8_off3 = (d3 / 32usize) * 9usize;

    // 1. Local sliding window (`K == V` tied)
    let loc_end = select(idx_end < local_len, idx_end, local_len);
    if idx_start < loc_end {
        for idx in idx_start..loc_end {
            let t = t_start + idx;
            let blk_idx = t / bs;
            let slot = t % bs;
            let phys_blk = block_table[blk_idx] as usize;
            let row_base = (phys_blk * bs + slot) * rstride;

            let k0 = read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub, kv_q8);
            let mut local_dot = vec4_dot(q0, k0);
            let k1 = if words_per_lane >= 2u32 {
                let kv = read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub, kv_q8);
                local_dot += vec4_dot(q1, kv);
                kv
            } else {
                Vector::<f32, Const<4>>::new(0.0f32)
            };
            let k2 = if words_per_lane == 4u32 {
                let kv = read_kv_vec4(k_cache, row_base, d2, q8_off2, in_sub, kv_q8);
                local_dot += vec4_dot(q2, kv);
                kv
            } else {
                Vector::<f32, Const<4>>::new(0.0f32)
            };
            let k3 = if words_per_lane == 4u32 {
                let kv = read_kv_vec4(k_cache, row_base, d3, q8_off3, in_sub, kv_q8);
                local_dot += vec4_dot(q3, kv);
                kv
            } else {
                Vector::<f32, Const<4>>::new(0.0f32)
            };

            let score = plane_sum(local_dot) * scale;
            let m_new = f32::max(m_i, score);
            let alpha = f32::exp(m_i - m_new);
            let p = f32::exp(score - m_new);
            let va = Vector::new(alpha);
            let vp = Vector::new(p);
            acc0 = fma(vp, k0, acc0 * va);
            if words_per_lane >= 2u32 {
                acc1 = fma(vp, k1, acc1 * va);
            }
            if words_per_lane == 4u32 {
                acc2 = fma(vp, k2, acc2 * va);
                acc3 = fma(vp, k3, acc3 * va);
            }
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
    }

    // 2. Selected compressed KV latent rows (`comp_kv [c, hd]`, `K == V`)
    let comp_start = select(idx_start > local_len, idx_start, local_len);
    if comp_start < idx_end {
        for idx in comp_start..idx_end {
            let s = idx - local_len;
            let c_idx = sel_comp_ids[comp_sel_base + s] as usize;
            let c_off = c_idx * hd;

            let c0 = load_sh_vec4(comp_kv, c_off + d0);
            let mut local_dot = vec4_dot(q0, c0);
            let c1 = if words_per_lane >= 2u32 {
                let cv = load_sh_vec4(comp_kv, c_off + d1);
                local_dot += vec4_dot(q1, cv);
                cv
            } else {
                Vector::<f32, Const<4>>::new(0.0f32)
            };
            let c2 = if words_per_lane == 4u32 {
                let cv = load_sh_vec4(comp_kv, c_off + d2);
                local_dot += vec4_dot(q2, cv);
                cv
            } else {
                Vector::<f32, Const<4>>::new(0.0f32)
            };
            let c3 = if words_per_lane == 4u32 {
                let cv = load_sh_vec4(comp_kv, c_off + d3);
                local_dot += vec4_dot(q3, cv);
                cv
            } else {
                Vector::<f32, Const<4>>::new(0.0f32)
            };

            let score = plane_sum(local_dot) * scale;
            let m_new = f32::max(m_i, score);
            let alpha = f32::exp(m_i - m_new);
            let p = f32::exp(score - m_new);
            let va = Vector::new(alpha);
            let vp = Vector::new(p);
            acc0 = fma(vp, c0, acc0 * va);
            if words_per_lane >= 2u32 {
                acc1 = fma(vp, c1, acc1 * va);
            }
            if words_per_lane == 4u32 {
                acc2 = fma(vp, c2, acc2 * va);
                acc3 = fma(vp, c3, acc3 * va);
            }
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
    }

    if direct_out {
        let inv_l = Vector::new(select(l_i > 0.0f32, 1.0f32 / l_i, 0.0f32));
        write_out_vec4(out, q_base + d0, acc0 * inv_l);
        if words_per_lane >= 2u32 {
            write_out_vec4(out, q_base + d1, acc1 * inv_l);
        }
        if words_per_lane == 4u32 {
            write_out_vec4(out, q_base + d2, acc2 * inv_l);
            write_out_vec4(out, q_base + d3, acc3 * inv_l);
        }
    } else {
        let bh = b * nh + h;
        let slot_base = (bh * n_splits + split_id) * (hd + 2usize);
        write_out_vec4(split_buf, slot_base + d0, acc0);
        if words_per_lane >= 2u32 {
            write_out_vec4(split_buf, slot_base + d1, acc1);
        }
        if words_per_lane == 4u32 {
            write_out_vec4(split_buf, slot_base + d2, acc2);
            write_out_vec4(split_buf, slot_base + d3, acc3);
        }
        if lane == 0usize {
            split_buf[slot_base + hd] = m_i;
            split_buf[slot_base + hd + 1usize] = l_i;
        }
    }
}

/// Sparse Paged FlashAttention (shared by Qwen 4 QSA, DeepSeek V4.1 CSA2, and MiniMax M3.1 MSA).
///
/// `selected_pos` has layout `[batch, n_kv_heads_idx, max_selected]` (where `n_kv_heads_idx == 1`
/// when shared across all heads like QSA/CSA2, or `n_kv_heads` for per-GQA-head MSA).
/// `selected_counts` has layout `[batch * n_kv_heads_idx]`.
#[cube(launch_unchecked)]
fn sparse_flash_attention_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    selected_pos: &[u32],
    selected_counts: &[u32],
    out: &mut [f32],
    n_heads: u32,
    n_kv_heads: u32,
    n_idx_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    max_selected: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let gqa_group = nh / nkv;
    let kv_h = h / gqa_group;
    let idx_h = if (n_idx_heads as usize) == 1usize {
        0usize
    } else {
        kv_h
    };
    let count_idx = b * (n_idx_heads as usize) + idx_h;
    let count = selected_counts[count_idx] as usize;
    let sel_base = count_idx * (max_selected as usize);

    let q_base = (b * nh + h) * hd;
    let d1 = tid + cdim;
    let q0 = if tid < hd { q[q_base + tid] } else { 0.0f32 };
    let q1 = if d1 < hd { q[q_base + d1] } else { 0.0f32 };

    let mut sh_planes = Shared::<[f32]>::new_slice(MAX_PLANES);
    let n_planes = cdim / (PLANE_DIM as usize);
    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
    }
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    for s in 0..count {
        let t = selected_pos[sel_base + s] as usize;
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let mut local_dot = 0.0f32;
        if tid < hd {
            local_dot += q0 * read_kv_elem(k_cache, row_base, tid, kv_q8);
        }
        if d1 < hd {
            local_dot += q1 * read_kv_elem(k_cache, row_base, d1, kv_q8);
        }
        let dot = cube_dot_reduce(local_dot, &mut sh_planes, n_planes);
        let score = dot * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        if tid < hd {
            let v0 = read_kv_elem(v_cache, row_base, tid, kv_q8);
            acc0 = acc0 * alpha + p * v0;
        }
        if d1 < hd {
            let v1 = read_kv_elem(v_cache, row_base, d1, kv_q8);
            acc1 = acc1 * alpha + p * v1;
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    if tid < hd {
        out[q_base + tid] = select(l_i > 0.0f32, acc0 / l_i, 0.0f32);
    }
    if d1 < hd {
        out[q_base + d1] = select(l_i > 0.0f32, acc1 / l_i, 0.0f32);
    }
}

/// Inkling 2 NoPE Relative-Position Bias Attention + Per-Query Learned Sink:
/// `score(pos_q, pos_k) = dot(Q, K) * scale + rel_logit(dist) - sink_logit[b, h]`
/// where `rel_bias` has shape `[rel_extent - 1, n_rel]` (or row `d = pos_q - pos_k`, `0` if `d >= rel_extent - 1`),
/// and softmax denominator includes a zero-sink `exp(0 - m)`.
#[cube(launch_unchecked)]
fn relpos_flash_attention_kernel(
    q: &[f32],
    rel: &[f32],
    rel_bias: &[f32],
    sink_logits: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    n_rel: u32,
    rel_extent_m1: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] kv_q8: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let gqa_group = nh / nkv;
    let kv_h = h / gqa_group;
    let pos_q = (pos_start as usize) + b;
    let kv_len = pos_q + 1usize;
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };

    let q_base = (b * nh + h) * hd;
    let rel_base = (b * nh + h) * (n_rel as usize);
    let sink_bias = sink_logits[b * nh + h];
    let d1 = tid + cdim;
    let q0 = if tid < hd { q[q_base + tid] } else { 0.0f32 };
    let q1 = if d1 < hd { q[q_base + d1] } else { 0.0f32 };

    let mut sh_planes = Shared::<[f32]>::new_slice(MAX_PLANES);
    let n_planes = cdim / (PLANE_DIM as usize);
    // Zero sink term: virtual logit = 0.0 with value = 0.0 -> m_i = 0.0, l_i = 1.0
    let mut m_i = 0.0f32;
    let mut l_i = 1.0f32;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    for t in t_start..kv_len {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let mut local_dot = 0.0f32;
        if tid < hd {
            local_dot += q0 * read_kv_elem(k_cache, row_base, tid, kv_q8);
        }
        if d1 < hd {
            local_dot += q1 * read_kv_elem(k_cache, row_base, d1, kv_q8);
        }
        let dot = cube_dot_reduce(local_dot, &mut sh_planes, n_planes);
        let dist = pos_q - t;
        let mut rel_term = 0.0f32;
        if dist < (rel_extent_m1 as usize) {
            let bias_row = dist * (n_rel as usize);
            for r in 0..(n_rel as usize) {
                rel_term += rel[rel_base + r] * rel_bias[bias_row + r];
            }
        }
        let score = dot * scale + rel_term - sink_bias;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        if tid < hd {
            let v0 = read_kv_elem(v_cache, row_base, tid, kv_q8);
            acc0 = acc0 * alpha + p * v0;
        }
        if d1 < hd {
            let v1 = read_kv_elem(v_cache, row_base, d1, kv_q8);
            acc1 = acc1 * alpha + p * v1;
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    if tid < hd {
        out[q_base + tid] = acc0 / l_i;
    }
    if d1 < hd {
        out[q_base + d1] = acc1 / l_i;
    }
}

/// Pass 1 of Split-KV RelPos FlashDecoding (`batch == 1`, Wave32, `head_dim in {128, 256, 512}`).
/// Parallelizes both `Q·K` and `rel · rel_bias` across lanes with zero `sync_cube()` barriers
/// and preserves the exact zero-sink virtual logit (`0.0`) via `split_id == 0`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn relpos_flash_attention_split_kv_kernel(
    q: &[f32],
    rel: &[f32],
    rel_bias: &[f32],
    sink_logits: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    split_buf: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    n_rel: u32,
    rel_extent_m1: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] kv_q8: bool,
    #[comptime] words_per_lane: u32,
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
    let pos_q = pos_start as usize;
    let kv_len = pos_q + 1usize;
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

    let q_base = h * hd;
    let pd = CUBE_DIM_X as usize;
    let d0 = lane * 4usize;
    let mut qv0 = Vector::<f32, Const<4>>::empty();
    qv0.insert(0usize, q[q_base + d0]);
    qv0.insert(1usize, q[q_base + d0 + 1usize]);
    qv0.insert(2usize, q[q_base + d0 + 2usize]);
    qv0.insert(3usize, q[q_base + d0 + 3usize]);

    let d1 = (lane + pd) * 4usize;
    let mut qv1 = Vector::<f32, Const<4>>::new(0.0f32);
    if words_per_lane >= 2u32 {
        qv1.insert(0usize, q[q_base + d1]);
        qv1.insert(1usize, q[q_base + d1 + 1usize]);
        qv1.insert(2usize, q[q_base + d1 + 2usize]);
        qv1.insert(3usize, q[q_base + d1 + 3usize]);
    }
    let d2 = (lane + pd * 2usize) * 4usize;
    let d3 = (lane + pd * 3usize) * 4usize;
    let mut qv2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut qv3 = Vector::<f32, Const<4>>::new(0.0f32);
    if words_per_lane == 4u32 {
        qv2.insert(0usize, q[q_base + d2]);
        qv2.insert(1usize, q[q_base + d2 + 1usize]);
        qv2.insert(2usize, q[q_base + d2 + 2usize]);
        qv2.insert(3usize, q[q_base + d2 + 3usize]);
        qv3.insert(0usize, q[q_base + d3]);
        qv3.insert(1usize, q[q_base + d3 + 1usize]);
        qv3.insert(2usize, q[q_base + d3 + 2usize]);
        qv3.insert(3usize, q[q_base + d3 + 3usize]);
    }

    let rel_base = h * (n_rel as usize);
    let sink_bias = sink_logits[h];
    // Zero sink term: virtual logit = 0.0 with value = 0.0 accounted for once on split_id == 0.
    let mut m_i = select(split_id == 0usize, 0.0f32, -1.0e30_f32);
    let mut l_i = select(split_id == 0usize, 1.0f32, 0.0f32);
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

    if s_start < s_end {
        for t in s_start..s_end {
            let blk_idx = t / (block_size as usize);
            let slot = t % (block_size as usize);
            let phys_blk = block_table[blk_idx] as usize;
            let row_base = ((phys_blk * (block_size as usize) + slot) * nkv + kv_h)
                * (row_stride_u32 as usize);

            let kd0 = qv0 * read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
            let mut local_dot = kd0.extract(0usize)
                + kd0.extract(1usize)
                + kd0.extract(2usize)
                + kd0.extract(3usize);
            if words_per_lane >= 2u32 {
                let kd1 = qv1 * read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
                local_dot += kd1.extract(0usize)
                    + kd1.extract(1usize)
                    + kd1.extract(2usize)
                    + kd1.extract(3usize);
            }
            if words_per_lane == 4u32 {
                let kd2 = qv2 * read_kv_vec4(k_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8);
                let kd3 = qv3 * read_kv_vec4(k_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8);
                local_dot += kd2.extract(0usize)
                    + kd2.extract(1usize)
                    + kd2.extract(2usize)
                    + kd2.extract(3usize)
                    + kd3.extract(0usize)
                    + kd3.extract(1usize)
                    + kd3.extract(2usize)
                    + kd3.extract(3usize);
            }

            let dist = pos_q - t;
            let mut rel_local = 0.0f32;
            if dist < (rel_extent_m1 as usize) {
                let bias_row = dist * (n_rel as usize);
                let mut r = lane;
                while r < (n_rel as usize) {
                    rel_local += rel[rel_base + r] * rel_bias[bias_row + r];
                    r += pd;
                }
            }
            let score = plane_sum(local_dot * scale + rel_local) - sink_bias;
            let m_new = f32::max(m_i, score);
            let alpha = f32::exp(m_i - m_new);
            let p = f32::exp(score - m_new);
            let va = Vector::new(alpha);
            let vp = Vector::new(p);

            acc0 = fma(
                vp,
                read_kv_vec4(v_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8),
                acc0 * va,
            );
            if words_per_lane >= 2u32 {
                acc1 = fma(
                    vp,
                    read_kv_vec4(v_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8),
                    acc1 * va,
                );
            }
            if words_per_lane == 4u32 {
                acc2 = fma(
                    vp,
                    read_kv_vec4(v_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8),
                    acc2 * va,
                );
                acc3 = fma(
                    vp,
                    read_kv_vec4(v_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8),
                    acc3 * va,
                );
            }
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
    }

    let split_stride = hd + 2usize;
    let slot_base = (h * split_kv_u + split_id) * split_stride;
    split_buf[slot_base + d0] = acc0.extract(0usize);
    split_buf[slot_base + d0 + 1usize] = acc0.extract(1usize);
    split_buf[slot_base + d0 + 2usize] = acc0.extract(2usize);
    split_buf[slot_base + d0 + 3usize] = acc0.extract(3usize);
    if words_per_lane >= 2u32 {
        split_buf[slot_base + d1] = acc1.extract(0usize);
        split_buf[slot_base + d1 + 1usize] = acc1.extract(1usize);
        split_buf[slot_base + d1 + 2usize] = acc1.extract(2usize);
        split_buf[slot_base + d1 + 3usize] = acc1.extract(3usize);
    }
    if words_per_lane == 4u32 {
        split_buf[slot_base + d2] = acc2.extract(0usize);
        split_buf[slot_base + d2 + 1usize] = acc2.extract(1usize);
        split_buf[slot_base + d2 + 2usize] = acc2.extract(2usize);
        split_buf[slot_base + d2 + 3usize] = acc2.extract(3usize);
        split_buf[slot_base + d3] = acc3.extract(0usize);
        split_buf[slot_base + d3 + 1usize] = acc3.extract(1usize);
        split_buf[slot_base + d3 + 2usize] = acc3.extract(2usize);
        split_buf[slot_base + d3 + 3usize] = acc3.extract(3usize);
    }
    if lane == 0usize {
        split_buf[slot_base + hd] = m_i;
        split_buf[slot_base + hd + 1usize] = l_i;
    }
}

/// Pass 1 of Split-KV RelPos FlashDecoding (`batch == 1`, Wave32, `head_dim == 64` or `32`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn relpos_flash_attention_split_kv_narrow_kernel(
    q: &[f32],
    rel: &[f32],
    rel_bias: &[f32],
    sink_logits: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    split_buf: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    n_rel: u32,
    rel_extent_m1: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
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
    let pos_q = pos_start as usize;
    let kv_len = pos_q + 1usize;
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

    let pd = CUBE_DIM_X as usize;
    let d0 = if elems_per_lane == 2u32 {
        lane * 2usize
    } else {
        lane
    };
    let q_base = h * hd;
    let q0 = q[q_base + d0];
    let q1 = if elems_per_lane == 2u32 {
        q[q_base + d0 + 1usize]
    } else {
        f32::new(0.0f32)
    };

    let rel_base = h * (n_rel as usize);
    let sink_bias = sink_logits[h];
    let mut m_i = select(split_id == 0usize, 0.0f32, -1.0e30_f32);
    let mut l_i = select(split_id == 0usize, 1.0f32, 0.0f32);
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if s_start < s_end {
        for t in s_start..s_end {
            let blk_idx = t / (block_size as usize);
            let slot = t % (block_size as usize);
            let phys_blk = block_table[blk_idx] as usize;
            let row_base = ((phys_blk * (block_size as usize) + slot) * nkv + kv_h)
                * (row_stride_u32 as usize);

            let mut local_dot = q0 * read_kv_elem(k_cache, row_base, d0, kv_q8);
            if elems_per_lane == 2u32 {
                local_dot += q1 * read_kv_elem(k_cache, row_base, d0 + 1usize, kv_q8);
            }

            let dist = pos_q - t;
            let mut rel_local = 0.0f32;
            if dist < (rel_extent_m1 as usize) {
                let bias_row = dist * (n_rel as usize);
                let mut r = lane;
                while r < (n_rel as usize) {
                    rel_local += rel[rel_base + r] * rel_bias[bias_row + r];
                    r += pd;
                }
            }
            let score = plane_sum(local_dot * scale + rel_local) - sink_bias;
            let m_new = f32::max(m_i, score);
            let alpha = f32::exp(m_i - m_new);
            let p = f32::exp(score - m_new);

            acc0 = fma(p, read_kv_elem(v_cache, row_base, d0, kv_q8), acc0 * alpha);
            if elems_per_lane == 2u32 {
                acc1 = fma(
                    p,
                    read_kv_elem(v_cache, row_base, d0 + 1usize, kv_q8),
                    acc1 * alpha,
                );
            }
            l_i = l_i * alpha + p;
            m_i = m_new;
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

/// Zero-barrier Wave32 single-plane RelPos FlashAttention (`batch >= 1`, `head_dim in {128, 256, 512}`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn relpos_flash_attention_plane_kernel(
    q: &[f32],
    rel: &[f32],
    rel_bias: &[f32],
    sink_logits: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    n_rel: u32,
    rel_extent_m1: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] kv_q8: bool,
    #[comptime] words_per_lane: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let pd = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let pos_q = (pos_start as usize) + b;
    let kv_len = pos_q + 1usize;
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };

    let q_base = (b * nh + h) * hd;
    let d0 = lane * 4usize;
    let mut qv0 = Vector::<f32, Const<4>>::empty();
    qv0.insert(0usize, q[q_base + d0]);
    qv0.insert(1usize, q[q_base + d0 + 1usize]);
    qv0.insert(2usize, q[q_base + d0 + 2usize]);
    qv0.insert(3usize, q[q_base + d0 + 3usize]);

    let d1 = (lane + pd) * 4usize;
    let mut qv1 = Vector::<f32, Const<4>>::new(0.0f32);
    if words_per_lane >= 2u32 {
        qv1.insert(0usize, q[q_base + d1]);
        qv1.insert(1usize, q[q_base + d1 + 1usize]);
        qv1.insert(2usize, q[q_base + d1 + 2usize]);
        qv1.insert(3usize, q[q_base + d1 + 3usize]);
    }
    let d2 = (lane + pd * 2usize) * 4usize;
    let d3 = (lane + pd * 3usize) * 4usize;
    let mut qv2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut qv3 = Vector::<f32, Const<4>>::new(0.0f32);
    if words_per_lane == 4u32 {
        qv2.insert(0usize, q[q_base + d2]);
        qv2.insert(1usize, q[q_base + d2 + 1usize]);
        qv2.insert(2usize, q[q_base + d2 + 2usize]);
        qv2.insert(3usize, q[q_base + d2 + 3usize]);
        qv3.insert(0usize, q[q_base + d3]);
        qv3.insert(1usize, q[q_base + d3 + 1usize]);
        qv3.insert(2usize, q[q_base + d3 + 2usize]);
        qv3.insert(3usize, q[q_base + d3 + 3usize]);
    }

    let rel_base = (b * nh + h) * (n_rel as usize);
    let sink_bias = sink_logits[b * nh + h];
    let mut m_i = 0.0f32;
    let mut l_i = 1.0f32;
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

    for t in t_start..kv_len {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let kd0 = qv0 * read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
        let mut local_dot =
            kd0.extract(0usize) + kd0.extract(1usize) + kd0.extract(2usize) + kd0.extract(3usize);
        if words_per_lane >= 2u32 {
            let kd1 = qv1 * read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
            local_dot += kd1.extract(0usize)
                + kd1.extract(1usize)
                + kd1.extract(2usize)
                + kd1.extract(3usize);
        }
        if words_per_lane == 4u32 {
            let kd2 = qv2 * read_kv_vec4(k_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8);
            let kd3 = qv3 * read_kv_vec4(k_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8);
            local_dot += kd2.extract(0usize)
                + kd2.extract(1usize)
                + kd2.extract(2usize)
                + kd2.extract(3usize)
                + kd3.extract(0usize)
                + kd3.extract(1usize)
                + kd3.extract(2usize)
                + kd3.extract(3usize);
        }

        let dist = pos_q - t;
        let mut rel_local = 0.0f32;
        if dist < (rel_extent_m1 as usize) {
            let bias_row = dist * (n_rel as usize);
            let mut r = lane;
            while r < (n_rel as usize) {
                rel_local += rel[rel_base + r] * rel_bias[bias_row + r];
                r += pd;
            }
        }
        let score = plane_sum(local_dot * scale + rel_local) - sink_bias;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);
        let va = Vector::new(alpha);
        let vp = Vector::new(p);

        acc0 = fma(
            vp,
            read_kv_vec4(v_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8),
            acc0 * va,
        );
        if words_per_lane >= 2u32 {
            acc1 = fma(
                vp,
                read_kv_vec4(v_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8),
                acc1 * va,
            );
        }
        if words_per_lane == 4u32 {
            acc2 = fma(
                vp,
                read_kv_vec4(v_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8),
                acc2 * va,
            );
            acc3 = fma(
                vp,
                read_kv_vec4(v_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8),
                acc3 * va,
            );
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    let inv_l = Vector::new(1.0f32 / l_i);
    let r0 = acc0 * inv_l;
    out[q_base + d0] = r0.extract(0usize);
    out[q_base + d0 + 1usize] = r0.extract(1usize);
    out[q_base + d0 + 2usize] = r0.extract(2usize);
    out[q_base + d0 + 3usize] = r0.extract(3usize);
    if words_per_lane >= 2u32 {
        let r1 = acc1 * inv_l;
        out[q_base + d1] = r1.extract(0usize);
        out[q_base + d1 + 1usize] = r1.extract(1usize);
        out[q_base + d1 + 2usize] = r1.extract(2usize);
        out[q_base + d1 + 3usize] = r1.extract(3usize);
    }
    if words_per_lane == 4u32 {
        let r2 = acc2 * inv_l;
        let r3 = acc3 * inv_l;
        out[q_base + d2] = r2.extract(0usize);
        out[q_base + d2 + 1usize] = r2.extract(1usize);
        out[q_base + d2 + 2usize] = r2.extract(2usize);
        out[q_base + d2 + 3usize] = r2.extract(3usize);
        out[q_base + d3] = r3.extract(0usize);
        out[q_base + d3 + 1usize] = r3.extract(1usize);
        out[q_base + d3 + 2usize] = r3.extract(2usize);
        out[q_base + d3 + 3usize] = r3.extract(3usize);
    }
}

/// Zero-barrier Wave32 single-plane RelPos FlashAttention (`batch >= 1`, `head_dim in {32, 64}`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn relpos_flash_attention_plane_narrow_kernel(
    q: &[f32],
    rel: &[f32],
    rel_bias: &[f32],
    sink_logits: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    n_rel: u32,
    rel_extent_m1: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] kv_q8: bool,
    #[comptime] elems_per_lane: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let pd = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let pos_q = (pos_start as usize) + b;
    let kv_len = pos_q + 1usize;
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };

    let d0 = if elems_per_lane == 2u32 {
        lane * 2usize
    } else {
        lane
    };
    let q_base = (b * nh + h) * hd;
    let q0 = q[q_base + d0];
    let q1 = if elems_per_lane == 2u32 {
        q[q_base + d0 + 1usize]
    } else {
        f32::new(0.0f32)
    };

    let rel_base = (b * nh + h) * (n_rel as usize);
    let sink_bias = sink_logits[b * nh + h];
    let mut m_i = 0.0f32;
    let mut l_i = 1.0f32;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    for t in t_start..kv_len {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let mut local_dot = q0 * read_kv_elem(k_cache, row_base, d0, kv_q8);
        if elems_per_lane == 2u32 {
            local_dot += q1 * read_kv_elem(k_cache, row_base, d0 + 1usize, kv_q8);
        }

        let dist = pos_q - t;
        let mut rel_local = 0.0f32;
        if dist < (rel_extent_m1 as usize) {
            let bias_row = dist * (n_rel as usize);
            let mut r = lane;
            while r < (n_rel as usize) {
                rel_local += rel[rel_base + r] * rel_bias[bias_row + r];
                r += pd;
            }
        }
        let score = plane_sum(local_dot * scale + rel_local) - sink_bias;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        acc0 = fma(p, read_kv_elem(v_cache, row_base, d0, kv_q8), acc0 * alpha);
        if elems_per_lane == 2u32 {
            acc1 = fma(
                p,
                read_kv_elem(v_cache, row_base, d0 + 1usize, kv_q8),
                acc1 * alpha,
            );
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    let inv_l = 1.0f32 / l_i;
    out[q_base + d0] = acc0 * inv_l;
    if elems_per_lane == 2u32 {
        out[q_base + d0 + 1usize] = acc1 * inv_l;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn flash_attention_ex(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    flash_attention_ex_with_split(
        dev,
        q,
        block_table,
        k_cache,
        v_cache,
        out,
        None,
        pos_start,
        batch,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        row_stride_u32,
        kv_q8,
        cfg,
    );
}

/// Zero-barrier single-plane online-softmax FlashAttention for narrow head dims (`head_dim == plane_dim`
/// or `2 * plane_dim`, i.e., `head_dim = 64` or `128` on Wave64, or `64` on Wave32).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn flash_attention_plane_narrow_kernel(
    q: &[f32],
    block_table: &[u32],
    seq_lens: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    max_blocks: u32,
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] elems_per_lane: u32,
    #[comptime] batched: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let kv_len = if batched {
        seq_lens[b] as usize
    } else {
        (pos_start as usize) + b + 1usize
    };
    let bt_base = if batched {
        b * (max_blocks as usize)
    } else {
        usize::new(0i64)
    };
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };

    let q_base = (b * nh + h) * hd;
    let d0 = if elems_per_lane == 2u32 {
        lane * 2usize
    } else {
        lane
    };
    let q0 = q[q_base + d0];
    let q1 = if elems_per_lane == 2u32 {
        q[q_base + d0 + 1usize]
    } else {
        f32::new(0.0f32)
    };

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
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
    if t_start < kv_len {
        let first_blk = t_start / bs;
        let last_blk = (kv_len - 1usize) / bs;
        let mut blk_idx = first_blk;
        while blk_idx <= last_blk {
            let phys_blk = block_table[bt_base + blk_idx] as usize;
            let slot_lo = select(blk_idx == first_blk, t_start % bs, 0usize);
            let slot_hi = select(blk_idx == last_blk, ((kv_len - 1usize) % bs) + 1usize, bs);
            let mut row_base = ((phys_blk * bs + slot_lo) * nkv + kv_h) * r_stride;
            for _slot in slot_lo..slot_hi {
                let local_dot = if elems_per_lane == 2u32 {
                    let kp = read_kv_pair(k_cache, row_base, d0, q8_off0, in_sub_w0, shift0, kv_q8);
                    q0 * kp.extract(0usize) + q1 * kp.extract(1usize)
                } else {
                    q0 * read_kv_elem(k_cache, row_base, d0, kv_q8)
                };

                let score = plane_sum(local_dot) * scale;
                let m_new = f32::max(m_i, score);
                let alpha = f32::exp(m_i - m_new);
                let p = f32::exp(score - m_new);

                if elems_per_lane == 2u32 {
                    let vp = read_kv_pair(v_cache, row_base, d0, q8_off0, in_sub_w0, shift0, kv_q8);
                    acc0 = fma(p, vp.extract(0usize), acc0 * alpha);
                    acc1 = fma(p, vp.extract(1usize), acc1 * alpha);
                } else {
                    let vv = read_kv_elem(v_cache, row_base, d0, kv_q8);
                    acc0 = fma(p, vv, acc0 * alpha);
                }

                l_i = l_i * alpha + p;
                m_i = m_new;
                row_base += slot_step;
            }
            blk_idx += 1usize;
        }
    }

    let inv_l = select(l_i > 0.0f32, 1.0f32 / l_i, 0.0f32);
    out[q_base + d0] = acc0 * inv_l;
    if elems_per_lane == 2u32 {
        out[q_base + d0 + 1usize] = acc1 * inv_l;
    }
}

/// Pass 1 of Split-KV FlashDecoding for narrow head dims (`head_dim == plane_dim` or `2 * plane_dim`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn flash_attention_split_kv_narrow_kernel(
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
        f32::new(0.0f32)
    };

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks && split_id == 0usize {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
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

                let score = plane_sum(local_dot) * scale;
                let m_new = f32::max(m_i, score);
                let alpha = f32::exp(m_i - m_new);
                let p = f32::exp(score - m_new);

                if elems_per_lane == 2u32 {
                    let vp = read_kv_pair(v_cache, row_base, d0, q8_off0, in_sub_w0, shift0, kv_q8);
                    acc0 = fma(p, vp.extract(0usize), acc0 * alpha);
                    acc1 = fma(p, vp.extract(1usize), acc1 * alpha);
                } else {
                    let vv = read_kv_elem(v_cache, row_base, d0, kv_q8);
                    acc0 = fma(p, vv, acc0 * alpha);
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
/// sharing each K/V row fetch across 4 GQA query heads (4x DRAM KV BW reduction).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn flash_attention_split_kv_gqa4_w64_kernel(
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

    let mut m0 = f32::new(-1.0e30_f32);
    let mut l0 = f32::new(0.0f32);
    let mut m1 = f32::new(-1.0e30_f32);
    let mut l1 = f32::new(0.0f32);
    let mut m2 = f32::new(-1.0e30_f32);
    let mut l2 = f32::new(0.0f32);
    let mut m3 = f32::new(-1.0e30_f32);
    let mut l3 = f32::new(0.0f32);
    if has_sinks && split_id == 0usize {
        m0 = sinks[h0];
        l0 = f32::new(1.0f32);
        m1 = sinks[h1];
        l1 = f32::new(1.0f32);
        m2 = sinks[h2];
        l2 = f32::new(1.0f32);
        m3 = sinks[h3];
        l3 = f32::new(1.0f32);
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

                let sc0 = plane_sum(q0a * ka + q0b * kb) * scale;
                let sc1 = plane_sum(q1a * ka + q1b * kb) * scale;
                let sc2 = plane_sum(q2a * ka + q2b * kb) * scale;
                let sc3 = plane_sum(q3a * ka + q3b * kb) * scale;

                let m0n = f32::max(m0, sc0);
                let al0 = f32::exp(m0 - m0n);
                let p0 = f32::exp(sc0 - m0n);
                let m1n = f32::max(m1, sc1);
                let al1 = f32::exp(m1 - m1n);
                let p1 = f32::exp(sc1 - m1n);
                let m2n = f32::max(m2, sc2);
                let al2 = f32::exp(m2 - m2n);
                let p2 = f32::exp(sc2 - m2n);
                let m3n = f32::max(m3, sc3);
                let al3 = f32::exp(m3 - m3n);
                let p3 = f32::exp(sc3 - m3n);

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
                m0 = m0n;
                l1 = l1 * al1 + p1;
                m1 = m1n;
                l2 = l2 * al2 + p2;
                m2 = m2n;
                l3 = l3 * al3 + p3;
                m3 = m3n;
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

/// Pass 2 of Split-KV FlashDecoding for narrow head dims (`elems_per_lane` in `{1, 2}`).
#[cube(launch_unchecked)]
fn flash_attention_split_reduce_narrow_kernel(
    split_buf: &[f32],
    out: &mut [f32],
    head_dim: u32,
    #[comptime] elems_per_lane: u32,
    #[comptime] split_kv: u32,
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

    let mut m_global = f32::new(-1.0e30_f32);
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
        let w_s = select(ls > 0.0f32, f32::exp(ms - m_global), 0.0f32);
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

/// Q-tiled Multi-Plane Prefill FlashAttention for `head_dim == 64` (`bc=16`) or `128` (`bc=8`).
/// Keeps LDS at `8 KiB` (`1024 * 4B * 2`) with `1` cooperative load pass per KV tile.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn flash_attention_prefill_tiled_narrow_kernel(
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

    let mut m_a = f32::new(-1.0e30_f32);
    let mut l_a = f32::new(0.0f32);
    let mut m_b = f32::new(-1.0e30_f32);
    let mut l_b = f32::new(0.0f32);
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

fn choose_split_kv(
    kv_span: usize,
    n_heads: usize,
    head_dim: usize,
    split_buf: Option<&GpuBuffer>,
) -> Option<(&GpuBuffer, u32)> {
    if kv_span < 64 {
        return None;
    }
    let sb = split_buf?;
    let desired = if kv_span > 4096 {
        32usize
    } else if kv_span >= 1024 {
        16usize
    } else if kv_span > 256 || n_heads <= 8 {
        8usize
    } else {
        4usize
    };
    let row_elems = n_heads * (head_dim + 2);
    for cand in [32usize, 16, 8, 4] {
        if cand <= desired && sb.len >= cand * row_elems {
            return Some((sb, cand as u32));
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn launch_split_kv_pass1(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    sinks_buf: &GpuBuffer,
    sb: &GpuBuffer,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    cfg: AttnConfig<'_>,
    has_sinks: bool,
    kv_q8: bool,
    words_per_lane: u32,
    split_kv: u32,
) {
    if n_heads.is_multiple_of(n_kv_heads)
        && (n_heads / n_kv_heads).is_multiple_of(4)
        && words_per_lane <= 4
    {
        unsafe {
            flash_attention_split_kv_gqa4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static((n_heads / 4) as u32, split_kv, 1),
                CubeDim::new_1d(dev.plane_size_min),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                sb.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                words_per_lane,
                split_kv,
            );
        }
    } else if n_heads.is_multiple_of(n_kv_heads)
        && (n_heads / n_kv_heads).is_multiple_of(2)
        && words_per_lane <= 2
    {
        unsafe {
            flash_attention_split_kv_pair_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static((n_heads / 2) as u32, split_kv, 1),
                CubeDim::new_1d(dev.plane_size_min),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                sb.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                words_per_lane,
                split_kv,
            );
        }
    } else {
        unsafe {
            flash_attention_split_kv_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_heads as u32, split_kv, 1),
                CubeDim::new_1d(dev.plane_size_min),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                sb.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                words_per_lane,
                split_kv,
            );
        }
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn flash_attention_ex_with_split(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out: &GpuBuffer,
    split_buf: Option<&GpuBuffer>,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    let has_sinks = cfg.sinks.is_some();
    let sinks_buf = cfg.sinks.unwrap_or(q);
    let prof_plane_dim = dev.profile.plane_dim as usize;
    if prof_plane_dim == 32
        && dev.supports_cmma_f16_f32
        && dev.profile.max_shared_mem_bytes >= wmma_flash_attn_required_lds(head_dim)
        && batch >= 16
        && (head_dim == 128 || head_dim == 256 || head_dim == 512)
        && n_heads.is_multiple_of(n_kv_heads)
    {
        let x_cubes = batch.div_ceil(16) as u32;
        unsafe {
            flash_attention_prefill_wmma_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(x_cubes, n_heads as u32, 1),
                CubeDim::new_1d(128),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                pos_start as u32,
                batch as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                row_stride_u32 as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                head_dim,
            );
        }
        dev.record_launch();
        return;
    }
    if !dev.supports_cmma_f16_f32
        && dev.supports_cmma8_f16_f32
        && prof_plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 32 * 1024
        && batch >= 16
        && (head_dim == 64 || head_dim == 128 || head_dim == 256)
        && n_heads.is_multiple_of(n_kv_heads)
    {
        let x_cubes = batch.div_ceil(16) as u32;
        unsafe {
            flash_attention_prefill_cmma8_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(x_cubes, n_heads as u32, 1),
                CubeDim::new_1d(128),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                pos_start as u32,
                batch as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                row_stride_u32 as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                head_dim,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 16
        && (head_dim == 64 || head_dim == 128 || head_dim == 256 || head_dim == 512)
        && dev.max_units_per_cube >= 256
        && (256usize).is_multiple_of(prof_plane_dim)
        && head_dim.is_multiple_of(4 * prof_plane_dim)
        && head_dim / (4 * prof_plane_dim) <= 4
    {
        let words_per_lane = (head_dim / (4 * prof_plane_dim)) as u32;
        let n_planes = 256 / prof_plane_dim;
        let q_per_wg = n_planes * 2;
        let x_cubes = batch.div_ceil(q_per_wg) as u32;
        unsafe {
            flash_attention_prefill_tiled_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(x_cubes, n_heads as u32, 1),
                CubeDim::new_1d(256),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                pos_start as u32,
                batch as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                row_stride_u32 as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                head_dim,
                words_per_lane,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 16
        && (head_dim == 64 || head_dim == 128)
        && dev.max_units_per_cube >= 256
        && (256usize).is_multiple_of(prof_plane_dim)
        && head_dim.is_multiple_of(prof_plane_dim)
        && (head_dim / prof_plane_dim) <= 4
    {
        let elems_per_lane = (head_dim / prof_plane_dim) as u32;
        let n_planes = 256 / prof_plane_dim;
        let q_per_wg = n_planes * 2;
        let x_cubes = batch.div_ceil(q_per_wg) as u32;
        unsafe {
            flash_attention_prefill_tiled_narrow_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(x_cubes, n_heads as u32, 1),
                CubeDim::new_1d(256),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                pos_start as u32,
                batch as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                row_stride_u32 as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                head_dim,
                elems_per_lane,
            );
        }
        dev.record_launch();
        return;
    }
    let plane_dim = dev.plane_size_min as usize;
    let kv_span = (pos_start + 1).min(if cfg.window_size > 0 {
        cfg.window_size
    } else {
        usize::MAX
    });
    let owned_split: GpuBuffer;
    let eff_split_buf = if split_buf.is_some() {
        split_buf
    } else if batch == 1 && kv_span >= 128 {
        let splits_needed = if kv_span > 4096 {
            32usize
        } else if kv_span >= 1024 {
            16usize
        } else {
            8usize
        };
        owned_split = dev.empty_f32(n_heads * splits_needed * (head_dim + 2));
        Some(&owned_split)
    } else {
        None
    };
    if head_dim == 4 * plane_dim || head_dim == 8 * plane_dim || head_dim == 16 * plane_dim {
        let words_per_lane = (head_dim / (4 * plane_dim)) as u32;
        if batch == 1
            && let Some((sb, split_kv)) = choose_split_kv(kv_span, n_heads, head_dim, eff_split_buf)
        {
            launch_split_kv_pass1(
                dev,
                q,
                block_table,
                k_cache,
                v_cache,
                sinks_buf,
                sb,
                pos_start,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                row_stride_u32,
                cfg,
                has_sinks,
                kv_q8,
                words_per_lane,
                split_kv,
            );
            unsafe {
                flash_attention_split_reduce_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, 1, 1),
                    CubeDim::new_1d(dev.plane_size_min),
                    sb.as_arg(),
                    out.as_arg(),
                    n_heads as u32,
                    head_dim as u32,
                    words_per_lane,
                    split_kv,
                );
            }
            dev.record_launch();
            return;
        }
        unsafe {
            flash_attention_plane_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, n_heads as u32, 1),
                CubeDim::new_1d(dev.plane_size_min),
                q.as_arg(),
                block_table.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                0u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                words_per_lane,
                false,
            );
        }
        dev.record_launch();
        return;
    }
    if plane_dim >= 32 && (head_dim == plane_dim || head_dim == 2 * plane_dim) {
        let elems_per_lane = (head_dim / plane_dim) as u32;
        if batch == 1
            && let Some((sb, split_kv)) = choose_split_kv(kv_span, n_heads, head_dim, eff_split_buf)
        {
            if elems_per_lane == 2u32
                && n_heads.is_multiple_of(n_kv_heads)
                && (n_heads / n_kv_heads).is_multiple_of(4)
            {
                unsafe {
                    flash_attention_split_kv_gqa4_w64_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static((n_heads / 4) as u32, split_kv, 1),
                        CubeDim::new_1d(dev.plane_size_min),
                        q.as_arg(),
                        block_table.as_arg(),
                        k_cache.as_arg(),
                        v_cache.as_arg(),
                        sinks_buf.as_arg(),
                        sb.as_arg(),
                        pos_start as u32,
                        n_heads as u32,
                        n_kv_heads as u32,
                        head_dim as u32,
                        block_size as u32,
                        row_stride_u32 as u32,
                        cfg.window_size as u32,
                        cfg.scale,
                        has_sinks,
                        kv_q8,
                        split_kv,
                    );
                }
            } else {
                unsafe {
                    flash_attention_split_kv_narrow_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static(n_heads as u32, split_kv, 1),
                        CubeDim::new_1d(dev.plane_size_min),
                        q.as_arg(),
                        block_table.as_arg(),
                        k_cache.as_arg(),
                        v_cache.as_arg(),
                        sinks_buf.as_arg(),
                        sb.as_arg(),
                        pos_start as u32,
                        n_heads as u32,
                        n_kv_heads as u32,
                        head_dim as u32,
                        block_size as u32,
                        row_stride_u32 as u32,
                        cfg.window_size as u32,
                        cfg.scale,
                        has_sinks,
                        kv_q8,
                        elems_per_lane,
                        split_kv,
                    );
                }
            }
            dev.record_launch();
            unsafe {
                flash_attention_split_reduce_narrow_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, 1, 1),
                    CubeDim::new_1d(dev.plane_size_min),
                    sb.as_arg(),
                    out.as_arg(),
                    head_dim as u32,
                    elems_per_lane,
                    split_kv,
                );
            }
            dev.record_launch();
            return;
        }
        unsafe {
            flash_attention_plane_narrow_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, n_heads as u32, 1),
                CubeDim::new_1d(dev.plane_size_min),
                q.as_arg(),
                block_table.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                0u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                elems_per_lane,
                false,
            );
        }
        dev.record_launch();
        return;
    }
    let cube_dim = (head_dim as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        flash_attention_ex_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            block_table.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            sinks_buf.as_arg(),
            out.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            0u32,
            cfg.window_size as u32,
            cfg.scale,
            has_sinks,
            kv_q8,
            false,
        );
    }
    dev.record_launch();
}

/// Multi-slot batched decode attention (`B <= MAX_SPEC_VERIFY_K`) reading per-slot `block_tables`
/// and `seq_lens`. Supports `F16`/`Q8_0` KV cache, sliding window, sinks, and `head_dim <= 512`.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_decode_batched(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_tables: &GpuBuffer,
    seq_lens: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    max_blocks: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    let has_sinks = cfg.sinks.is_some();
    let sinks_buf = cfg.sinks.unwrap_or(q);
    let plane_dim = dev.plane_size_min as usize;
    if plane_dim >= 8
        && (head_dim == 4 * plane_dim || head_dim == 8 * plane_dim || head_dim == 16 * plane_dim)
    {
        let words_per_lane = (head_dim / (4 * plane_dim)) as u32;
        unsafe {
            flash_attention_plane_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, n_heads as u32, 1),
                CubeDim::new_1d(dev.plane_size_min),
                q.as_arg(),
                block_tables.as_arg(),
                seq_lens.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                0u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                max_blocks as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                words_per_lane,
                true,
            );
        }
        dev.record_launch();
        return;
    }
    if plane_dim >= 8 && (head_dim == plane_dim || head_dim == 2 * plane_dim) {
        let elems_per_lane = (head_dim / plane_dim) as u32;
        unsafe {
            flash_attention_plane_narrow_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, n_heads as u32, 1),
                CubeDim::new_1d(dev.plane_size_min),
                q.as_arg(),
                block_tables.as_arg(),
                seq_lens.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                0u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                max_blocks as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                elems_per_lane,
                true,
            );
        }
        dev.record_launch();
        return;
    }
    let cube_dim = (head_dim as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        flash_attention_ex_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            block_tables.as_arg(),
            seq_lens.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            sinks_buf.as_arg(),
            out.as_arg(),
            0u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            max_blocks as u32,
            cfg.window_size as u32,
            cfg.scale,
            has_sinks,
            kv_q8,
            true,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn flash_attention_decode_q8_1(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out_qs: &GpuBuffer,
    out_scales: &GpuBuffer,
    split_buf: Option<&GpuBuffer>,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) -> bool {
    let plane_dim = dev.plane_size_min as usize;
    if plane_dim < 8
        || (head_dim != 4 * plane_dim && head_dim != 8 * plane_dim && head_dim != 16 * plane_dim)
    {
        return false;
    }
    let has_sinks = cfg.sinks.is_some();
    let sinks_buf = cfg.sinks.unwrap_or(q);
    let words_per_lane = (head_dim / (4 * plane_dim)) as u32;
    let kv_span = (pos_start + 1).min(if cfg.window_size > 0 {
        cfg.window_size
    } else {
        usize::MAX
    });
    if let Some((sb, split_kv)) = choose_split_kv(kv_span, n_heads, head_dim, split_buf) {
        launch_split_kv_pass1(
            dev,
            q,
            block_table,
            k_cache,
            v_cache,
            sinks_buf,
            sb,
            pos_start,
            n_heads,
            n_kv_heads,
            head_dim,
            block_size,
            row_stride_u32,
            cfg,
            has_sinks,
            kv_q8,
            words_per_lane,
            split_kv,
        );
        unsafe {
            flash_attention_split_reduce_q8_1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_heads as u32, 1, 1),
                CubeDim::new_1d(dev.plane_size_min),
                sb.as_arg(),
                out_qs.as_arg(),
                out_scales.as_arg(),
                head_dim as u32,
                words_per_lane,
                split_kv,
            );
        }
        dev.record_launch();
        return true;
    }

    unsafe {
        flash_attention_plane_q8_1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_heads as u32, 1, 1),
            CubeDim::new_1d(dev.plane_size_min),
            q.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            sinks_buf.as_arg(),
            out_qs.as_arg(),
            out_scales.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            cfg.window_size as u32,
            cfg.scale,
            has_sinks,
            kv_q8,
            words_per_lane,
        );
    }
    dev.record_launch();
    true
}

#[allow(clippy::too_many_arguments)]
pub fn flash_attention_with_split(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out: &GpuBuffer,
    split_buf: Option<&GpuBuffer>,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
) {
    flash_attention_ex_with_split(
        dev,
        q,
        block_table,
        k_cache,
        v_cache,
        out,
        split_buf,
        pos_start,
        batch,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        row_stride_u32,
        kv_q8,
        AttnConfig::standard(head_dim),
    );
}

#[allow(clippy::too_many_arguments)]
pub fn flash_attention(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
) {
    flash_attention_ex(
        dev,
        q,
        block_table,
        k_cache,
        v_cache,
        out,
        pos_start,
        batch,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        row_stride_u32,
        kv_q8,
        AttnConfig::standard(head_dim),
    );
}

/// Barrier-free wave-64 sparse FlashAttention (`head_dim = 256`, 4 planes per WG, 4 dims/lane).
/// Avoids shared memory and workgroup barriers by reducing QK dot products with `plane_sum`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn sparse_flash_attention_plane256_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    selected_pos: &[u32],
    selected_counts: &[u32],
    out: &mut [f32],
    n_heads: u32,
    n_kv_heads: u32,
    n_idx_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    max_selected: u32,
    scale: f32,
    batch: u32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
) {
    let n_planes = (CUBE_DIM_X as usize) / 64usize;
    let pair_idx = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let nh = n_heads as usize;
    let total_pairs = (batch as usize) * nh;
    let valid = pair_idx < total_pairs;

    let b = if valid { pair_idx / nh } else { 0usize };
    let h = if valid { pair_idx % nh } else { 0usize };
    let lane = UNIT_POS_PLANE as usize;
    let hd = head_dim as usize;
    let nkv = n_kv_heads as usize;
    let gqa_group = nh / nkv;
    let kv_h = h / gqa_group;
    let idx_h = if (n_idx_heads as usize) == 1usize {
        0usize
    } else {
        kv_h
    };
    let count_idx = b * (n_idx_heads as usize) + idx_h;
    let count = if valid {
        selected_counts[count_idx] as usize
    } else {
        0usize
    };
    let sel_base = count_idx * (max_selected as usize);

    let d0 = lane;
    let d1 = lane + 64usize;
    let d2 = lane + 128usize;
    let d3 = lane + 192usize;

    let q_base = (b * nh + h) * hd;
    let q0 = if valid { q[q_base + d0] } else { 0.0f32 };
    let q1 = if valid { q[q_base + d1] } else { 0.0f32 };
    let q2 = if valid { q[q_base + d2] } else { 0.0f32 };
    let q3 = if valid { q[q_base + d3] } else { 0.0f32 };

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks && valid {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
    }
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    for s in 0..count {
        let t = selected_pos[sel_base + s] as usize;
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let local_dot = q0 * read_kv_elem(k_cache, row_base, d0, kv_q8)
            + q1 * read_kv_elem(k_cache, row_base, d1, kv_q8)
            + q2 * read_kv_elem(k_cache, row_base, d2, kv_q8)
            + q3 * read_kv_elem(k_cache, row_base, d3, kv_q8);
        let dot = plane_sum(local_dot);
        let score = dot * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        acc0 = acc0 * alpha + p * read_kv_elem(v_cache, row_base, d0, kv_q8);
        acc1 = acc1 * alpha + p * read_kv_elem(v_cache, row_base, d1, kv_q8);
        acc2 = acc2 * alpha + p * read_kv_elem(v_cache, row_base, d2, kv_q8);
        acc3 = acc3 * alpha + p * read_kv_elem(v_cache, row_base, d3, kv_q8);
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    if valid {
        let inv_l = select(l_i > 0.0f32, 1.0f32 / l_i, 0.0f32);
        out[q_base + d0] = acc0 * inv_l;
        out[q_base + d1] = acc1 * inv_l;
        out[q_base + d2] = acc2 * inv_l;
        out[q_base + d3] = acc3 * inv_l;
    }
}

/// Sparse 4-head GQA Split-KV Flash-Decoding (`words_per_lane <= 4`, Wave32, `batch == 1`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
fn sparse_flash_attention_split_kv_gqa4_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    selected_pos: &[u32],
    selected_counts: &[u32],
    split_buf: &mut [f32],
    n_heads: u32,
    n_kv_heads: u32,
    n_idx_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    max_selected: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] words_per_lane: u32,
    #[comptime] split_kv: u32,
) {
    let n_splits = split_kv as usize;
    let h0 = (CUBE_POS_X as usize) * 4usize;
    let h1 = h0 + 1usize;
    let h2 = h0 + 2usize;
    let h3 = h0 + 3usize;
    let split_id = CUBE_POS_Y as usize;
    let b = CUBE_POS_Z as usize;
    let lane = UNIT_POS_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h0 / (nh / nkv);
    let idx_h = if (n_idx_heads as usize) == 1usize {
        0usize
    } else {
        kv_h
    };
    let count_idx = b * (n_idx_heads as usize) + idx_h;
    let count = selected_counts[count_idx] as usize;
    let sel_base = count_idx * (max_selected as usize);
    let chunk = count.div_ceil(n_splits);
    let s_start = split_id * chunk;
    let s_end_raw = s_start + chunk;
    let s_end = select(s_end_raw < count, s_end_raw, count);

    let pd = CUBE_DIM_X as usize;
    let d0 = lane * 4usize;
    let d1 = (lane + pd) * 4usize;
    let d2 = (lane + pd * 2usize) * 4usize;
    let d3 = (lane + pd * 3usize) * 4usize;

    let q_b0 = (b * nh + h0) * hd;
    let q_b1 = (b * nh + h1) * hd;
    let q_b2 = (b * nh + h2) * hd;
    let q_b3 = (b * nh + h3) * hd;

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

    let mut m0 = f32::new(-1.0e30_f32);
    let mut l0 = f32::new(0.0f32);
    let mut m1 = f32::new(-1.0e30_f32);
    let mut l1 = f32::new(0.0f32);
    let mut m2 = f32::new(-1.0e30_f32);
    let mut l2 = f32::new(0.0f32);
    let mut m3 = f32::new(-1.0e30_f32);
    let mut l3 = f32::new(0.0f32);
    if has_sinks && split_id == 0usize {
        m0 = sinks[h0];
        l0 = f32::new(1.0f32);
        m1 = sinks[h1];
        l1 = f32::new(1.0f32);
        m2 = sinks[h2];
        l2 = f32::new(1.0f32);
        m3 = sinks[h3];
        l3 = f32::new(1.0f32);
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

    if s_start < s_end {
        for s in s_start..s_end {
            let t = selected_pos[sel_base + s] as usize;
            let blk_idx = t / (block_size as usize);
            let slot = t % (block_size as usize);
            let phys_blk = block_table[blk_idx] as usize;
            let row_base = ((phys_blk * (block_size as usize) + slot) * nkv + kv_h)
                * (row_stride_u32 as usize);

            let k0 = read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
            let mut dot0 = vec4_dot(q0_0, k0);
            let mut dot1 = vec4_dot(q1_0, k0);
            let mut dot2 = vec4_dot(q2_0, k0);
            let mut dot3 = vec4_dot(q3_0, k0);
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

            let sc0 = plane_sum(dot0) * scale;
            let sc1 = plane_sum(dot1) * scale;
            let sc2 = plane_sum(dot2) * scale;
            let sc3 = plane_sum(dot3) * scale;

            let m0n = f32::max(m0, sc0);
            let al0 = f32::exp(m0 - m0n);
            let p0 = f32::exp(sc0 - m0n);
            let va0 = Vector::new(al0);
            let vp0 = Vector::new(p0);

            let m1n = f32::max(m1, sc1);
            let al1 = f32::exp(m1 - m1n);
            let p1 = f32::exp(sc1 - m1n);
            let va1 = Vector::new(al1);
            let vp1 = Vector::new(p1);

            let m2n = f32::max(m2, sc2);
            let al2 = f32::exp(m2 - m2n);
            let p2 = f32::exp(sc2 - m2n);
            let va2 = Vector::new(al2);
            let vp2 = Vector::new(p2);

            let m3n = f32::max(m3, sc3);
            let al3 = f32::exp(m3 - m3n);
            let p3 = f32::exp(sc3 - m3n);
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
            m0 = m0n;
            l1 = l1 * al1 + p1;
            m1 = m1n;
            l2 = l2 * al2 + p2;
            m2 = m2n;
            l3 = l3 * al3 + p3;
            m3 = m3n;
        }
    }

    let split_stride = hd + 2usize;
    let sl0 = ((b * nh + h0) * n_splits + split_id) * split_stride;
    let sl1 = ((b * nh + h1) * n_splits + split_id) * split_stride;
    let sl2 = ((b * nh + h2) * n_splits + split_id) * split_stride;
    let sl3 = ((b * nh + h3) * n_splits + split_id) * split_stride;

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

/// Zero-barrier Wave32 Sparse FlashAttention (`head_dim == 256`, `8` elements/lane).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn sparse_flash_attention_plane256_w32_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    selected_pos: &[u32],
    selected_counts: &[u32],
    out: &mut [f32],
    n_heads: u32,
    n_kv_heads: u32,
    n_idx_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    max_selected: u32,
    scale: f32,
    batch: u32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
) {
    let n_planes = (CUBE_DIM_X as usize) / 32usize;
    let pair_idx = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let nh = n_heads as usize;
    let total_pairs = (batch as usize) * nh;
    let valid = pair_idx < total_pairs;

    let b = if valid { pair_idx / nh } else { 0usize };
    let h = if valid { pair_idx % nh } else { 0usize };
    let lane = UNIT_POS_PLANE as usize;
    let hd = head_dim as usize;
    let nkv = n_kv_heads as usize;
    let gqa_group = nh / nkv;
    let kv_h = h / gqa_group;
    let idx_h = if (n_idx_heads as usize) == 1usize {
        0usize
    } else {
        kv_h
    };
    let count_idx = b * (n_idx_heads as usize) + idx_h;
    let count = if valid {
        selected_counts[count_idx] as usize
    } else {
        0usize
    };
    let sel_base = count_idx * (max_selected as usize);

    let d0 = lane * 4usize;
    let d1 = (lane + 32usize) * 4usize;
    let sub0 = d0 / 32usize;
    let in_sub_w0 = (d0 % 32usize) / 4usize;
    let q8_off0 = sub0 * 9usize;
    let sub1 = d1 / 32usize;
    let in_sub_w1 = (d1 % 32usize) / 4usize;
    let q8_off1 = sub1 * 9usize;

    let q_base = (b * nh + h) * hd;
    let q0 = if valid {
        load_sh_vec4(q, q_base + d0)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };
    let q1 = if valid {
        load_sh_vec4(q, q_base + d1)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks && valid {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
    }
    let mut a0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1 = Vector::<f32, Const<4>>::new(0.0f32);

    for s in 0..count {
        let t = selected_pos[sel_base + s] as usize;
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let k0 = read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
        let k1 = read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
        let dot = vec4_dot(q0, k0) + vec4_dot(q1, k1);
        let score = plane_sum(dot) * scale;
        let m_new = f32::max(m_i, score);
        let alpha = Vector::new(f32::exp(m_i - m_new));
        let p = Vector::new(f32::exp(score - m_new));
        let v0 = read_kv_vec4(v_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
        let v1 = read_kv_vec4(v_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
        a0 = fma(p, v0, a0 * alpha);
        a1 = fma(p, v1, a1 * alpha);
        l_i = l_i * f32::exp(m_i - m_new) + f32::exp(score - m_new);
        m_i = m_new;
    }

    if valid {
        let inv_l = Vector::new(select(l_i > 0.0f32, 1.0f32 / l_i, 0.0f32));
        store_sh_vec4(out, q_base + d0, a0 * inv_l);
        store_sh_vec4(out, q_base + d1, a1 * inv_l);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn sparse_flash_attention(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    selected_pos: &GpuBuffer,
    selected_counts: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    n_idx_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    max_selected: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    sparse_flash_attention_with_split(
        dev,
        q,
        block_table,
        k_cache,
        v_cache,
        selected_pos,
        selected_counts,
        out,
        None,
        batch,
        n_heads,
        n_kv_heads,
        n_idx_heads,
        head_dim,
        block_size,
        row_stride_u32,
        max_selected,
        kv_q8,
        cfg,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn sparse_flash_attention_with_split(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    selected_pos: &GpuBuffer,
    selected_counts: &GpuBuffer,
    out: &GpuBuffer,
    split_scratch: Option<&GpuBuffer>,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    n_idx_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    max_selected: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    let has_sinks = cfg.sinks.is_some();
    let sinks_buf = cfg.sinks.unwrap_or(q);
    let words_per_lane = if dev.profile.plane_dim == 32 && head_dim.is_multiple_of(128) {
        head_dim / 128
    } else {
        0
    };
    if (1..=4).contains(&batch)
        && dev.profile.plane_dim == 32
        && max_selected >= 128
        && n_heads.is_multiple_of(4)
        && (n_heads / n_kv_heads.max(1)).is_multiple_of(4)
        && (words_per_lane == 1 || words_per_lane == 2 || words_per_lane == 4)
    {
        let split_kv = 16usize;
        let needed = batch * n_heads * split_kv * (head_dim + 2);
        let owned;
        let split_buf = match split_scratch {
            Some(sb) if sb.len >= needed => sb,
            _ => {
                owned = dev.empty_f32(needed);
                &owned
            }
        };
        unsafe {
            sparse_flash_attention_split_kv_gqa4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static((n_heads / 4) as u32, split_kv as u32, batch as u32),
                CubeDim::new_1d(32),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                selected_pos.as_arg(),
                selected_counts.as_arg(),
                split_buf.as_arg(),
                n_heads as u32,
                n_kv_heads as u32,
                n_idx_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                max_selected as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                words_per_lane as u32,
                split_kv as u32,
            );
            flash_attention_split_reduce_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_heads as u32, batch as u32, 1),
                CubeDim::new_1d(32),
                split_buf.as_arg(),
                out.as_arg(),
                n_heads as u32,
                head_dim as u32,
                words_per_lane as u32,
                split_kv as u32,
            );
        }
        dev.record_launch();
        dev.record_launch();
        return;
    }
    if head_dim == 256 && dev.profile.plane_dim == 32 && dev.max_units_per_cube >= 128 {
        let total_pairs = batch * n_heads;
        let cubes_x = total_pairs.div_ceil(4).max(1) as u32;
        unsafe {
            sparse_flash_attention_plane256_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, 1, 1),
                CubeDim::new_1d(128),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                selected_pos.as_arg(),
                selected_counts.as_arg(),
                out.as_arg(),
                n_heads as u32,
                n_kv_heads as u32,
                n_idx_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                max_selected as u32,
                cfg.scale,
                batch as u32,
                has_sinks,
                kv_q8,
            );
        }
        dev.record_launch();
        return;
    }
    if head_dim == 256 && dev.profile.plane_dim == 64 && dev.max_units_per_cube >= 256 {
        let total_pairs = batch * n_heads;
        let cubes_x = total_pairs.div_ceil(4).max(1) as u32;
        unsafe {
            sparse_flash_attention_plane256_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, 1, 1),
                CubeDim::new_1d(256),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                selected_pos.as_arg(),
                selected_counts.as_arg(),
                out.as_arg(),
                n_heads as u32,
                n_kv_heads as u32,
                n_idx_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                max_selected as u32,
                cfg.scale,
                batch as u32,
                has_sinks,
                kv_q8,
            );
        }
        dev.record_launch();
        return;
    }
    let cube_dim = (head_dim as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        sparse_flash_attention_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            sinks_buf.as_arg(),
            selected_pos.as_arg(),
            selected_counts.as_arg(),
            out.as_arg(),
            n_heads as u32,
            n_kv_heads as u32,
            n_idx_heads as u32,
            head_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            max_selected as u32,
            cfg.scale,
            has_sinks,
            kv_q8,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn relpos_flash_attention(
    dev: &UmaDevice,
    q: &GpuBuffer,
    rel: &GpuBuffer,
    rel_bias: &GpuBuffer,
    sink_logits: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_rel: usize,
    rel_extent: usize,
    block_size: usize,
    row_stride_u32: usize,
    window_size: usize,
    scale: f32,
    kv_q8: bool,
) {
    relpos_flash_attention_with_split(
        dev,
        q,
        rel,
        rel_bias,
        sink_logits,
        block_table,
        k_cache,
        v_cache,
        out,
        None,
        pos_start,
        batch,
        n_heads,
        n_kv_heads,
        head_dim,
        n_rel,
        rel_extent,
        block_size,
        row_stride_u32,
        window_size,
        scale,
        kv_q8,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn relpos_flash_attention_with_split(
    dev: &UmaDevice,
    q: &GpuBuffer,
    rel: &GpuBuffer,
    rel_bias: &GpuBuffer,
    sink_logits: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out: &GpuBuffer,
    split_buf: Option<&GpuBuffer>,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_rel: usize,
    rel_extent: usize,
    block_size: usize,
    row_stride_u32: usize,
    window_size: usize,
    scale: f32,
    kv_q8: bool,
) {
    let rel_bias_rows = (rel_bias.byte_len() / (4 * n_rel.max(1))).min(rel_extent);
    let plane_dim = dev.profile.plane_dim as usize;
    let kv_span = (pos_start + 1).min(if window_size > 0 {
        window_size
    } else {
        usize::MAX
    });
    if batch == 1
        && plane_dim == 32
        && n_heads.is_multiple_of(n_kv_heads)
        && let Some((sb, split_kv)) = choose_split_kv(kv_span, n_heads, head_dim, split_buf)
    {
        if head_dim == 128 || head_dim == 256 || head_dim == 512 {
            let words_per_lane = (head_dim / 128) as u32;
            unsafe {
                relpos_flash_attention_split_kv_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, split_kv, 1),
                    CubeDim::new_1d(32),
                    q.as_arg(),
                    rel.as_arg(),
                    rel_bias.as_arg(),
                    sink_logits.as_arg(),
                    block_table.as_arg(),
                    k_cache.as_arg(),
                    v_cache.as_arg(),
                    sb.as_arg(),
                    pos_start as u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    n_rel as u32,
                    rel_bias_rows as u32,
                    block_size as u32,
                    row_stride_u32 as u32,
                    window_size as u32,
                    scale,
                    kv_q8,
                    words_per_lane,
                    split_kv,
                );
                flash_attention_split_reduce_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, 1, 1),
                    CubeDim::new_1d(32),
                    sb.as_arg(),
                    out.as_arg(),
                    n_heads as u32,
                    head_dim as u32,
                    words_per_lane,
                    split_kv,
                );
            }
            dev.record_launch();
            dev.record_launch();
            return;
        }
        if head_dim == 32 || head_dim == 64 {
            let elems_per_lane = (head_dim / 32) as u32;
            unsafe {
                relpos_flash_attention_split_kv_narrow_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, split_kv, 1),
                    CubeDim::new_1d(32),
                    q.as_arg(),
                    rel.as_arg(),
                    rel_bias.as_arg(),
                    sink_logits.as_arg(),
                    block_table.as_arg(),
                    k_cache.as_arg(),
                    v_cache.as_arg(),
                    sb.as_arg(),
                    pos_start as u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    n_rel as u32,
                    rel_bias_rows as u32,
                    block_size as u32,
                    row_stride_u32 as u32,
                    window_size as u32,
                    scale,
                    kv_q8,
                    elems_per_lane,
                    split_kv,
                );
                flash_attention_split_reduce_narrow_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, 1, 1),
                    CubeDim::new_1d(32),
                    sb.as_arg(),
                    out.as_arg(),
                    head_dim as u32,
                    elems_per_lane,
                    split_kv,
                );
            }
            dev.record_launch();
            dev.record_launch();
            return;
        }
    }
    if plane_dim == 32 && n_heads.is_multiple_of(n_kv_heads) {
        if head_dim == 128 || head_dim == 256 || head_dim == 512 {
            let words_per_lane = (head_dim / 128) as u32;
            unsafe {
                relpos_flash_attention_plane_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(batch as u32, n_heads as u32, 1),
                    CubeDim::new_1d(32),
                    q.as_arg(),
                    rel.as_arg(),
                    rel_bias.as_arg(),
                    sink_logits.as_arg(),
                    block_table.as_arg(),
                    k_cache.as_arg(),
                    v_cache.as_arg(),
                    out.as_arg(),
                    pos_start as u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    n_rel as u32,
                    rel_bias_rows as u32,
                    block_size as u32,
                    row_stride_u32 as u32,
                    window_size as u32,
                    scale,
                    kv_q8,
                    words_per_lane,
                );
            }
            dev.record_launch();
            return;
        }
        if head_dim == 32 || head_dim == 64 {
            let elems_per_lane = (head_dim / 32) as u32;
            unsafe {
                relpos_flash_attention_plane_narrow_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(batch as u32, n_heads as u32, 1),
                    CubeDim::new_1d(32),
                    q.as_arg(),
                    rel.as_arg(),
                    rel_bias.as_arg(),
                    sink_logits.as_arg(),
                    block_table.as_arg(),
                    k_cache.as_arg(),
                    v_cache.as_arg(),
                    out.as_arg(),
                    pos_start as u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    n_rel as u32,
                    rel_bias_rows as u32,
                    block_size as u32,
                    row_stride_u32 as u32,
                    window_size as u32,
                    scale,
                    kv_q8,
                    elems_per_lane,
                );
            }
            dev.record_launch();
            return;
        }
    }
    let cube_dim = (head_dim as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        relpos_flash_attention_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            rel.as_arg(),
            rel_bias.as_arg(),
            sink_logits.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            out.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            n_rel as u32,
            rel_bias_rows as u32,
            block_size as u32,
            row_stride_u32 as u32,
            window_size as u32,
            scale,
            kv_q8,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn csa2_flash_attention(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    comp_kv: &GpuBuffer,
    sel_comp_ids: &GpuBuffer,
    sel_comp_counts: &GpuBuffer,
    out: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    max_sel_comp: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    csa2_flash_attention_with_split(
        dev,
        q,
        block_table,
        k_cache,
        comp_kv,
        sel_comp_ids,
        sel_comp_counts,
        out,
        None,
        pos_start,
        batch,
        n_heads,
        head_dim,
        block_size,
        row_stride_u32,
        max_sel_comp,
        kv_q8,
        cfg,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn csa2_flash_attention_with_split(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    comp_kv: &GpuBuffer,
    sel_comp_ids: &GpuBuffer,
    sel_comp_counts: &GpuBuffer,
    out: &GpuBuffer,
    split_buf: Option<&GpuBuffer>,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    max_sel_comp: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    if batch == 0 || n_heads == 0 {
        return;
    }
    let has_sinks = cfg.sinks.is_some();
    let sinks_buf = cfg.sinks.unwrap_or(q);
    if dev.profile.plane_dim == 32 && (head_dim == 128 || head_dim == 256 || head_dim == 512) {
        let words_per_lane = (head_dim / 128) as u32;
        let split_kv = if batch == 1 {
            if let Some(sb) = split_buf {
                let kv_visible = if cfg.window_size > 0 {
                    (pos_start + 1).min(cfg.window_size)
                } else {
                    pos_start + 1
                };
                let est_len = kv_visible + max_sel_comp;
                let max_splits_buf = sb.len / (n_heads * (head_dim + 2)).max(1);
                let mut picked = 1u32;
                for cand in [32u32, 16, 8, 4, 2] {
                    if (cand as usize) <= max_splits_buf && est_len >= (cand as usize) * 32 {
                        picked = cand;
                        break;
                    }
                }
                picked
            } else {
                1u32
            }
        } else {
            1u32
        };

        if split_kv > 1 {
            let sb = split_buf.unwrap();
            unsafe {
                csa2_flash_attention_split_kv_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, split_kv, 1),
                    CubeDim::new_1d(32),
                    q.as_arg(),
                    block_table.as_arg(),
                    k_cache.as_arg(),
                    comp_kv.as_arg(),
                    sel_comp_ids.as_arg(),
                    sel_comp_counts.as_arg(),
                    sinks_buf.as_arg(),
                    out.as_arg(),
                    sb.as_arg(),
                    pos_start as u32,
                    n_heads as u32,
                    head_dim as u32,
                    block_size as u32,
                    row_stride_u32 as u32,
                    cfg.window_size as u32,
                    max_sel_comp as u32,
                    cfg.scale,
                    words_per_lane,
                    has_sinks,
                    kv_q8,
                    split_kv,
                    false,
                );
                flash_attention_split_reduce_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, 1, 1),
                    CubeDim::new_1d(32),
                    sb.as_arg(),
                    out.as_arg(),
                    n_heads as u32,
                    head_dim as u32,
                    words_per_lane,
                    split_kv,
                );
            }
            dev.record_launch();
            dev.record_launch();
            return;
        }

        unsafe {
            csa2_flash_attention_split_kv_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_heads as u32, 1, batch as u32),
                CubeDim::new_1d(32),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                comp_kv.as_arg(),
                sel_comp_ids.as_arg(),
                sel_comp_counts.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                out.as_arg(),
                pos_start as u32,
                n_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                cfg.window_size as u32,
                max_sel_comp as u32,
                cfg.scale,
                words_per_lane,
                has_sinks,
                kv_q8,
                1u32,
                true,
            );
        }
        dev.record_launch();
        return;
    }

    let cube_dim = (head_dim as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        csa2_flash_attention_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            comp_kv.as_arg(),
            sel_comp_ids.as_arg(),
            sel_comp_counts.as_arg(),
            sinks_buf.as_arg(),
            out.as_arg(),
            pos_start as u32,
            n_heads as u32,
            head_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            cfg.window_size as u32,
            max_sel_comp as u32,
            cfg.scale,
            has_sinks,
            kv_q8,
        );
    }
    dev.record_launch();
}

// ============================================================================
// HY4-Flash Zero-Duplicate-Load Absorbed MLA Attention (`K_dim=576, V_dim=512`)
// ============================================================================

/// 4-head GQA Split-KV FlashMLA absorbed-KV kernel (`k_dim = 576`, `v_dim = 512`, Wave32, `n_kv_heads = 1`).
/// Loads each key row `[512 latent | 64 rope]` ONCE per 4 query heads and reuses the `512`-dim
/// prefix directly from registers as `V` (`0` duplicate reads).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
fn mla_flash_attention_576_split_kv_gqa4_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    sinks: &[f32],
    split_buf: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] split_kv: u32,
    #[comptime] direct_out: bool,
) {
    let n_splits = split_kv as usize;
    let h0 = (CUBE_POS_X as usize) * 4usize;
    let h1 = h0 + 1usize;
    let h2 = h0 + 2usize;
    let h3 = h0 + 3usize;
    let split_id = CUBE_POS_Y as usize;
    let b = CUBE_POS_Z as usize;
    let lane = UNIT_POS_X as usize;
    let nh = n_heads as usize;
    let k_dim = 576usize;
    let v_dim = 512usize;
    let pos_q = (pos_start as usize) + b;
    let win = window_size as usize;
    let start_t = if win > 0usize && pos_q >= win {
        pos_q + 1usize - win
    } else {
        0usize
    };
    let vis_len = pos_q + 1usize - start_t;
    let chunk = vis_len.div_ceil(n_splits);
    let t_start = start_t + split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < pos_q + 1usize, t_end_raw, pos_q + 1usize);

    let d0 = lane * 4usize;
    let d1 = (lane + 32usize) * 4usize;
    let d2 = (lane + 64usize) * 4usize;
    let d3 = (lane + 96usize) * 4usize;
    let has_pe = lane < 16usize;
    let d_pe = v_dim + select(has_pe, lane, 0usize) * 4usize;

    let qb0 = (b * nh + h0) * k_dim;
    let qb1 = (b * nh + h1) * k_dim;
    let qb2 = (b * nh + h2) * k_dim;
    let qb3 = (b * nh + h3) * k_dim;

    let q0_0 = load_sh_vec4(q, qb0 + d0);
    let q0_1 = load_sh_vec4(q, qb0 + d1);
    let q0_2 = load_sh_vec4(q, qb0 + d2);
    let q0_3 = load_sh_vec4(q, qb0 + d3);
    let q1_0 = load_sh_vec4(q, qb1 + d0);
    let q1_1 = load_sh_vec4(q, qb1 + d1);
    let q1_2 = load_sh_vec4(q, qb1 + d2);
    let q1_3 = load_sh_vec4(q, qb1 + d3);
    let q2_0 = load_sh_vec4(q, qb2 + d0);
    let q2_1 = load_sh_vec4(q, qb2 + d1);
    let q2_2 = load_sh_vec4(q, qb2 + d2);
    let q2_3 = load_sh_vec4(q, qb2 + d3);
    let q3_0 = load_sh_vec4(q, qb3 + d0);
    let q3_1 = load_sh_vec4(q, qb3 + d1);
    let q3_2 = load_sh_vec4(q, qb3 + d2);
    let q3_3 = load_sh_vec4(q, qb3 + d3);

    let q0_pe = if has_pe {
        load_sh_vec4(q, qb0 + d_pe)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };
    let q1_pe = if has_pe {
        load_sh_vec4(q, qb1 + d_pe)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };
    let q2_pe = if has_pe {
        load_sh_vec4(q, qb2 + d_pe)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };
    let q3_pe = if has_pe {
        load_sh_vec4(q, qb3 + d_pe)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };

    let mut m0 = f32::new(-1.0e30_f32);
    let mut l0 = f32::new(0.0f32);
    let mut m1 = f32::new(-1.0e30_f32);
    let mut l1 = f32::new(0.0f32);
    let mut m2 = f32::new(-1.0e30_f32);
    let mut l2 = f32::new(0.0f32);
    let mut m3 = f32::new(-1.0e30_f32);
    let mut l3 = f32::new(0.0f32);
    if has_sinks && split_id == 0usize {
        m0 = sinks[h0];
        l0 = f32::new(1.0f32);
        m1 = sinks[h1];
        l1 = f32::new(1.0f32);
        m2 = sinks[h2];
        l2 = f32::new(1.0f32);
        m3 = sinks[h3];
        l3 = f32::new(1.0f32);
    }

    let mut a0_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a0_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a0_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a0_3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a2_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a2_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a2_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a2_3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a3_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a3_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a3_2 = Vector::<f32, Const<4>>::new(0.0f32);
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
    let sub_pe = d_pe / 32usize;
    let in_sub_wpe = (d_pe % 32usize) / 4usize;
    let q8_off_pe = sub_pe * 9usize;

    if t_start < t_end {
        for t in t_start..t_end {
            let blk_idx = t / (block_size as usize);
            let slot = t % (block_size as usize);
            let phys_blk = block_table[blk_idx] as usize;
            let row_base = (phys_blk * (block_size as usize) + slot) * (row_stride_u32 as usize);

            let k0 = read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
            let k1 = read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
            let k2 = read_kv_vec4(k_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8);
            let k3 = read_kv_vec4(k_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8);

            let mut dot0 =
                vec4_dot(q0_0, k0) + vec4_dot(q0_1, k1) + vec4_dot(q0_2, k2) + vec4_dot(q0_3, k3);
            let mut dot1 =
                vec4_dot(q1_0, k0) + vec4_dot(q1_1, k1) + vec4_dot(q1_2, k2) + vec4_dot(q1_3, k3);
            let mut dot2 =
                vec4_dot(q2_0, k0) + vec4_dot(q2_1, k1) + vec4_dot(q2_2, k2) + vec4_dot(q2_3, k3);
            let mut dot3 =
                vec4_dot(q3_0, k0) + vec4_dot(q3_1, k1) + vec4_dot(q3_2, k2) + vec4_dot(q3_3, k3);

            if has_pe {
                let kpe = read_kv_vec4(k_cache, row_base, d_pe, q8_off_pe, in_sub_wpe, kv_q8);
                dot0 += vec4_dot(q0_pe, kpe);
                dot1 += vec4_dot(q1_pe, kpe);
                dot2 += vec4_dot(q2_pe, kpe);
                dot3 += vec4_dot(q3_pe, kpe);
            }

            let sc0 = plane_sum(dot0) * scale;
            let sc1 = plane_sum(dot1) * scale;
            let sc2 = plane_sum(dot2) * scale;
            let sc3 = plane_sum(dot3) * scale;

            let m0n = f32::max(m0, sc0);
            let al0 = f32::exp(m0 - m0n);
            let p0 = f32::exp(sc0 - m0n);
            let va0 = Vector::new(al0);
            let vp0 = Vector::new(p0);
            l0 = l0 * al0 + p0;
            m0 = m0n;

            let m1n = f32::max(m1, sc1);
            let al1 = f32::exp(m1 - m1n);
            let p1 = f32::exp(sc1 - m1n);
            let va1 = Vector::new(al1);
            let vp1 = Vector::new(p1);
            l1 = l1 * al1 + p1;
            m1 = m1n;

            let m2n = f32::max(m2, sc2);
            let al2 = f32::exp(m2 - m2n);
            let p2 = f32::exp(sc2 - m2n);
            let va2 = Vector::new(al2);
            let vp2 = Vector::new(p2);
            l2 = l2 * al2 + p2;
            m2 = m2n;

            let m3n = f32::max(m3, sc3);
            let al3 = f32::exp(m3 - m3n);
            let p3 = f32::exp(sc3 - m3n);
            let va3 = Vector::new(al3);
            let vp3 = Vector::new(p3);
            l3 = l3 * al3 + p3;
            m3 = m3n;

            a0_0 = fma(vp0, k0, a0_0 * va0);
            a0_1 = fma(vp0, k1, a0_1 * va0);
            a0_2 = fma(vp0, k2, a0_2 * va0);
            a0_3 = fma(vp0, k3, a0_3 * va0);

            a1_0 = fma(vp1, k0, a1_0 * va1);
            a1_1 = fma(vp1, k1, a1_1 * va1);
            a1_2 = fma(vp1, k2, a1_2 * va1);
            a1_3 = fma(vp1, k3, a1_3 * va1);

            a2_0 = fma(vp2, k0, a2_0 * va2);
            a2_1 = fma(vp2, k1, a2_1 * va2);
            a2_2 = fma(vp2, k2, a2_2 * va2);
            a2_3 = fma(vp2, k3, a2_3 * va2);

            a3_0 = fma(vp3, k0, a3_0 * va3);
            a3_1 = fma(vp3, k1, a3_1 * va3);
            a3_2 = fma(vp3, k2, a3_2 * va3);
            a3_3 = fma(vp3, k3, a3_3 * va3);
        }
    }

    if direct_out {
        let inv_l0 = select(l0 > 0.0f32, 1.0f32 / l0, 0.0f32);
        let inv_l1 = select(l1 > 0.0f32, 1.0f32 / l1, 0.0f32);
        let inv_l2 = select(l2 > 0.0f32, 1.0f32 / l2, 0.0f32);
        let inv_l3 = select(l3 > 0.0f32, 1.0f32 / l3, 0.0f32);
        let ob0 = (b * nh + h0) * v_dim;
        let ob1 = (b * nh + h1) * v_dim;
        let ob2 = (b * nh + h2) * v_dim;
        let ob3 = (b * nh + h3) * v_dim;
        let v_inv0 = Vector::<f32, Const<4>>::new(inv_l0);
        let v_inv1 = Vector::<f32, Const<4>>::new(inv_l1);
        let v_inv2 = Vector::<f32, Const<4>>::new(inv_l2);
        let v_inv3 = Vector::<f32, Const<4>>::new(inv_l3);
        store_sh_vec4(split_buf, ob0 + d0, a0_0 * v_inv0);
        store_sh_vec4(split_buf, ob0 + d1, a0_1 * v_inv0);
        store_sh_vec4(split_buf, ob0 + d2, a0_2 * v_inv0);
        store_sh_vec4(split_buf, ob0 + d3, a0_3 * v_inv0);
        store_sh_vec4(split_buf, ob1 + d0, a1_0 * v_inv1);
        store_sh_vec4(split_buf, ob1 + d1, a1_1 * v_inv1);
        store_sh_vec4(split_buf, ob1 + d2, a1_2 * v_inv1);
        store_sh_vec4(split_buf, ob1 + d3, a1_3 * v_inv1);
        store_sh_vec4(split_buf, ob2 + d0, a2_0 * v_inv2);
        store_sh_vec4(split_buf, ob2 + d1, a2_1 * v_inv2);
        store_sh_vec4(split_buf, ob2 + d2, a2_2 * v_inv2);
        store_sh_vec4(split_buf, ob2 + d3, a2_3 * v_inv2);
        store_sh_vec4(split_buf, ob3 + d0, a3_0 * v_inv3);
        store_sh_vec4(split_buf, ob3 + d1, a3_1 * v_inv3);
        store_sh_vec4(split_buf, ob3 + d2, a3_2 * v_inv3);
        store_sh_vec4(split_buf, ob3 + d3, a3_3 * v_inv3);
    } else {
        let split_stride = v_dim + 2usize;
        let sl0 = ((b * nh + h0) * n_splits + split_id) * split_stride;
        let sl1 = ((b * nh + h1) * n_splits + split_id) * split_stride;
        let sl2 = ((b * nh + h2) * n_splits + split_id) * split_stride;
        let sl3 = ((b * nh + h3) * n_splits + split_id) * split_stride;

        store_sh_vec4(split_buf, sl0 + d0, a0_0);
        store_sh_vec4(split_buf, sl0 + d1, a0_1);
        store_sh_vec4(split_buf, sl0 + d2, a0_2);
        store_sh_vec4(split_buf, sl0 + d3, a0_3);
        store_sh_vec4(split_buf, sl1 + d0, a1_0);
        store_sh_vec4(split_buf, sl1 + d1, a1_1);
        store_sh_vec4(split_buf, sl1 + d2, a1_2);
        store_sh_vec4(split_buf, sl1 + d3, a1_3);
        store_sh_vec4(split_buf, sl2 + d0, a2_0);
        store_sh_vec4(split_buf, sl2 + d1, a2_1);
        store_sh_vec4(split_buf, sl2 + d2, a2_2);
        store_sh_vec4(split_buf, sl2 + d3, a2_3);
        store_sh_vec4(split_buf, sl3 + d0, a3_0);
        store_sh_vec4(split_buf, sl3 + d1, a3_1);
        store_sh_vec4(split_buf, sl3 + d2, a3_2);
        store_sh_vec4(split_buf, sl3 + d3, a3_3);
        if lane == 0usize {
            split_buf[sl0 + v_dim] = m0;
            split_buf[sl0 + v_dim + 1usize] = l0;
            split_buf[sl1 + v_dim] = m1;
            split_buf[sl1 + v_dim + 1usize] = l1;
            split_buf[sl2 + v_dim] = m2;
            split_buf[sl2 + v_dim + 1usize] = l2;
            split_buf[sl3 + v_dim] = m3;
            split_buf[sl3 + v_dim + 1usize] = l3;
        }
    }
}

/// 4-head GQA Split-KV Sparse FlashMLA absorbed-KV kernel (`k_dim = 576`, `v_dim = 512`, Wave32).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
fn mla_sparse_flash_attention_576_split_kv_gqa4_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    sinks: &[f32],
    selected_pos: &[u32],
    selected_counts: &[u32],
    split_buf: &mut [f32],
    n_heads: u32,
    block_size: u32,
    row_stride_u32: u32,
    max_selected: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] split_kv: u32,
    #[comptime] direct_out: bool,
) {
    let n_splits = split_kv as usize;
    let h0 = (CUBE_POS_X as usize) * 4usize;
    let h1 = h0 + 1usize;
    let h2 = h0 + 2usize;
    let h3 = h0 + 3usize;
    let split_id = CUBE_POS_Y as usize;
    let b = CUBE_POS_Z as usize;
    let lane = UNIT_POS_X as usize;
    let nh = n_heads as usize;
    let k_dim = 576usize;
    let v_dim = 512usize;
    let count = selected_counts[b] as usize;
    let sel_base = b * (max_selected as usize);
    let chunk = count.div_ceil(n_splits);
    let s_start = split_id * chunk;
    let s_end_raw = s_start + chunk;
    let s_end = select(s_end_raw < count, s_end_raw, count);

    let d0 = lane * 4usize;
    let d1 = (lane + 32usize) * 4usize;
    let d2 = (lane + 64usize) * 4usize;
    let d3 = (lane + 96usize) * 4usize;
    let has_pe = lane < 16usize;
    let d_pe = v_dim + select(has_pe, lane, 0usize) * 4usize;

    let qb0 = (b * nh + h0) * k_dim;
    let qb1 = (b * nh + h1) * k_dim;
    let qb2 = (b * nh + h2) * k_dim;
    let qb3 = (b * nh + h3) * k_dim;

    let q0_0 = load_sh_vec4(q, qb0 + d0);
    let q0_1 = load_sh_vec4(q, qb0 + d1);
    let q0_2 = load_sh_vec4(q, qb0 + d2);
    let q0_3 = load_sh_vec4(q, qb0 + d3);
    let q1_0 = load_sh_vec4(q, qb1 + d0);
    let q1_1 = load_sh_vec4(q, qb1 + d1);
    let q1_2 = load_sh_vec4(q, qb1 + d2);
    let q1_3 = load_sh_vec4(q, qb1 + d3);
    let q2_0 = load_sh_vec4(q, qb2 + d0);
    let q2_1 = load_sh_vec4(q, qb2 + d1);
    let q2_2 = load_sh_vec4(q, qb2 + d2);
    let q2_3 = load_sh_vec4(q, qb2 + d3);
    let q3_0 = load_sh_vec4(q, qb3 + d0);
    let q3_1 = load_sh_vec4(q, qb3 + d1);
    let q3_2 = load_sh_vec4(q, qb3 + d2);
    let q3_3 = load_sh_vec4(q, qb3 + d3);

    let q0_pe = if has_pe {
        load_sh_vec4(q, qb0 + d_pe)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };
    let q1_pe = if has_pe {
        load_sh_vec4(q, qb1 + d_pe)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };
    let q2_pe = if has_pe {
        load_sh_vec4(q, qb2 + d_pe)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };
    let q3_pe = if has_pe {
        load_sh_vec4(q, qb3 + d_pe)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };

    let mut m0 = f32::new(-1.0e30_f32);
    let mut l0 = f32::new(0.0f32);
    let mut m1 = f32::new(-1.0e30_f32);
    let mut l1 = f32::new(0.0f32);
    let mut m2 = f32::new(-1.0e30_f32);
    let mut l2 = f32::new(0.0f32);
    let mut m3 = f32::new(-1.0e30_f32);
    let mut l3 = f32::new(0.0f32);
    if has_sinks && split_id == 0usize {
        m0 = sinks[h0];
        l0 = f32::new(1.0f32);
        m1 = sinks[h1];
        l1 = f32::new(1.0f32);
        m2 = sinks[h2];
        l2 = f32::new(1.0f32);
        m3 = sinks[h3];
        l3 = f32::new(1.0f32);
    }

    let mut a0_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a0_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a0_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a0_3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a2_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a2_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a2_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a2_3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a3_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a3_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a3_2 = Vector::<f32, Const<4>>::new(0.0f32);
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
    let sub_pe = d_pe / 32usize;
    let in_sub_wpe = (d_pe % 32usize) / 4usize;
    let q8_off_pe = sub_pe * 9usize;

    if s_start < s_end {
        for s in s_start..s_end {
            let t = selected_pos[sel_base + s] as usize;
            let blk_idx = t / (block_size as usize);
            let slot = t % (block_size as usize);
            let phys_blk = block_table[blk_idx] as usize;
            let row_base = (phys_blk * (block_size as usize) + slot) * (row_stride_u32 as usize);

            let k0 = read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
            let k1 = read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
            let k2 = read_kv_vec4(k_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8);
            let k3 = read_kv_vec4(k_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8);

            let mut dot0 =
                vec4_dot(q0_0, k0) + vec4_dot(q0_1, k1) + vec4_dot(q0_2, k2) + vec4_dot(q0_3, k3);
            let mut dot1 =
                vec4_dot(q1_0, k0) + vec4_dot(q1_1, k1) + vec4_dot(q1_2, k2) + vec4_dot(q1_3, k3);
            let mut dot2 =
                vec4_dot(q2_0, k0) + vec4_dot(q2_1, k1) + vec4_dot(q2_2, k2) + vec4_dot(q2_3, k3);
            let mut dot3 =
                vec4_dot(q3_0, k0) + vec4_dot(q3_1, k1) + vec4_dot(q3_2, k2) + vec4_dot(q3_3, k3);

            if has_pe {
                let kpe = read_kv_vec4(k_cache, row_base, d_pe, q8_off_pe, in_sub_wpe, kv_q8);
                dot0 += vec4_dot(q0_pe, kpe);
                dot1 += vec4_dot(q1_pe, kpe);
                dot2 += vec4_dot(q2_pe, kpe);
                dot3 += vec4_dot(q3_pe, kpe);
            }

            let sc0 = plane_sum(dot0) * scale;
            let sc1 = plane_sum(dot1) * scale;
            let sc2 = plane_sum(dot2) * scale;
            let sc3 = plane_sum(dot3) * scale;

            let m0n = f32::max(m0, sc0);
            let al0 = f32::exp(m0 - m0n);
            let p0 = f32::exp(sc0 - m0n);
            let va0 = Vector::new(al0);
            let vp0 = Vector::new(p0);
            l0 = l0 * al0 + p0;
            m0 = m0n;

            let m1n = f32::max(m1, sc1);
            let al1 = f32::exp(m1 - m1n);
            let p1 = f32::exp(sc1 - m1n);
            let va1 = Vector::new(al1);
            let vp1 = Vector::new(p1);
            l1 = l1 * al1 + p1;
            m1 = m1n;

            let m2n = f32::max(m2, sc2);
            let al2 = f32::exp(m2 - m2n);
            let p2 = f32::exp(sc2 - m2n);
            let va2 = Vector::new(al2);
            let vp2 = Vector::new(p2);
            l2 = l2 * al2 + p2;
            m2 = m2n;

            let m3n = f32::max(m3, sc3);
            let al3 = f32::exp(m3 - m3n);
            let p3 = f32::exp(sc3 - m3n);
            let va3 = Vector::new(al3);
            let vp3 = Vector::new(p3);
            l3 = l3 * al3 + p3;
            m3 = m3n;

            a0_0 = fma(vp0, k0, a0_0 * va0);
            a0_1 = fma(vp0, k1, a0_1 * va0);
            a0_2 = fma(vp0, k2, a0_2 * va0);
            a0_3 = fma(vp0, k3, a0_3 * va0);

            a1_0 = fma(vp1, k0, a1_0 * va1);
            a1_1 = fma(vp1, k1, a1_1 * va1);
            a1_2 = fma(vp1, k2, a1_2 * va1);
            a1_3 = fma(vp1, k3, a1_3 * va1);

            a2_0 = fma(vp2, k0, a2_0 * va2);
            a2_1 = fma(vp2, k1, a2_1 * va2);
            a2_2 = fma(vp2, k2, a2_2 * va2);
            a2_3 = fma(vp2, k3, a2_3 * va2);

            a3_0 = fma(vp3, k0, a3_0 * va3);
            a3_1 = fma(vp3, k1, a3_1 * va3);
            a3_2 = fma(vp3, k2, a3_2 * va3);
            a3_3 = fma(vp3, k3, a3_3 * va3);
        }
    }

    if direct_out {
        let inv_l0 = select(l0 > 0.0f32, 1.0f32 / l0, 0.0f32);
        let inv_l1 = select(l1 > 0.0f32, 1.0f32 / l1, 0.0f32);
        let inv_l2 = select(l2 > 0.0f32, 1.0f32 / l2, 0.0f32);
        let inv_l3 = select(l3 > 0.0f32, 1.0f32 / l3, 0.0f32);
        let ob0 = (b * nh + h0) * v_dim;
        let ob1 = (b * nh + h1) * v_dim;
        let ob2 = (b * nh + h2) * v_dim;
        let ob3 = (b * nh + h3) * v_dim;
        let v_inv0 = Vector::<f32, Const<4>>::new(inv_l0);
        let v_inv1 = Vector::<f32, Const<4>>::new(inv_l1);
        let v_inv2 = Vector::<f32, Const<4>>::new(inv_l2);
        let v_inv3 = Vector::<f32, Const<4>>::new(inv_l3);
        store_sh_vec4(split_buf, ob0 + d0, a0_0 * v_inv0);
        store_sh_vec4(split_buf, ob0 + d1, a0_1 * v_inv0);
        store_sh_vec4(split_buf, ob0 + d2, a0_2 * v_inv0);
        store_sh_vec4(split_buf, ob0 + d3, a0_3 * v_inv0);
        store_sh_vec4(split_buf, ob1 + d0, a1_0 * v_inv1);
        store_sh_vec4(split_buf, ob1 + d1, a1_1 * v_inv1);
        store_sh_vec4(split_buf, ob1 + d2, a1_2 * v_inv1);
        store_sh_vec4(split_buf, ob1 + d3, a1_3 * v_inv1);
        store_sh_vec4(split_buf, ob2 + d0, a2_0 * v_inv2);
        store_sh_vec4(split_buf, ob2 + d1, a2_1 * v_inv2);
        store_sh_vec4(split_buf, ob2 + d2, a2_2 * v_inv2);
        store_sh_vec4(split_buf, ob2 + d3, a2_3 * v_inv2);
        store_sh_vec4(split_buf, ob3 + d0, a3_0 * v_inv3);
        store_sh_vec4(split_buf, ob3 + d1, a3_1 * v_inv3);
        store_sh_vec4(split_buf, ob3 + d2, a3_2 * v_inv3);
        store_sh_vec4(split_buf, ob3 + d3, a3_3 * v_inv3);
    } else {
        let split_stride = v_dim + 2usize;
        let sl0 = ((b * nh + h0) * n_splits + split_id) * split_stride;
        let sl1 = ((b * nh + h1) * n_splits + split_id) * split_stride;
        let sl2 = ((b * nh + h2) * n_splits + split_id) * split_stride;
        let sl3 = ((b * nh + h3) * n_splits + split_id) * split_stride;

        store_sh_vec4(split_buf, sl0 + d0, a0_0);
        store_sh_vec4(split_buf, sl0 + d1, a0_1);
        store_sh_vec4(split_buf, sl0 + d2, a0_2);
        store_sh_vec4(split_buf, sl0 + d3, a0_3);
        store_sh_vec4(split_buf, sl1 + d0, a1_0);
        store_sh_vec4(split_buf, sl1 + d1, a1_1);
        store_sh_vec4(split_buf, sl1 + d2, a1_2);
        store_sh_vec4(split_buf, sl1 + d3, a1_3);
        store_sh_vec4(split_buf, sl2 + d0, a2_0);
        store_sh_vec4(split_buf, sl2 + d1, a2_1);
        store_sh_vec4(split_buf, sl2 + d2, a2_2);
        store_sh_vec4(split_buf, sl2 + d3, a2_3);
        store_sh_vec4(split_buf, sl3 + d0, a3_0);
        store_sh_vec4(split_buf, sl3 + d1, a3_1);
        store_sh_vec4(split_buf, sl3 + d2, a3_2);
        store_sh_vec4(split_buf, sl3 + d3, a3_3);
        if lane == 0usize {
            split_buf[sl0 + v_dim] = m0;
            split_buf[sl0 + v_dim + 1usize] = l0;
            split_buf[sl1 + v_dim] = m1;
            split_buf[sl1 + v_dim + 1usize] = l1;
            split_buf[sl2 + v_dim] = m2;
            split_buf[sl2 + v_dim + 1usize] = l2;
            split_buf[sl3 + v_dim] = m3;
            split_buf[sl3 + v_dim + 1usize] = l3;
        }
    }
}

/// Generic absorbed-KV FlashMLA kernel supporting arbitrary `k_dim = v_dim + rope_dim <= 1024`,
/// causal window (`window_size`), and sinks (`k_cache` read once for both `K` and `V = K[..v_dim]`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
fn mla_flash_attention_generic_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    sinks: &[f32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    k_dim: u32,
    v_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let nh = n_heads as usize;
    let kd = k_dim as usize;
    let vd = v_dim as usize;
    let q_base = (b * nh + h) * kd;
    let out_base = (b * nh + h) * vd;
    let pos_q = (pos_start as usize) + b;
    let win = window_size as usize;
    let start_t = if win > 0usize && pos_q >= win {
        pos_q + 1usize - win
    } else {
        0usize
    };

    let mut acc = Array::<f32>::new(4usize);
    #[unroll]
    for it in 0..4usize {
        acc[it] = 0.0f32;
    }
    let mut sh_dot = Shared::<[f32]>::new_slice(MAX_PLANES);
    let n_planes = cdim / (PLANE_DIM as usize);

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = 0.0f32;
    if has_sinks {
        m_i = sinks[h];
        l_i = 1.0f32;
    }

    for t in start_t..=pos_q {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base = (phys_blk * (block_size as usize) + slot) * (row_stride_u32 as usize);

        let mut local_dot = 0.0f32;
        let mut d = tid;
        while d < kd {
            let k_val = read_kv_elem(k_cache, row_base, d, kv_q8);
            local_dot += q[q_base + d] * k_val;
            d += cdim;
        }
        let pdot = plane_sum(local_dot);
        if UNIT_POS_PLANE == 0u32 {
            sh_dot[PLANE_POS as usize] = pdot;
        }
        sync_cube();
        let mut full_dot = 0.0f32;
        for pl in 0..n_planes {
            full_dot += sh_dot[pl];
        }
        let score = full_dot * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        #[unroll]
        for it in 0..4usize {
            let dv = tid + it * cdim;
            if dv < vd {
                let v_val = read_kv_elem(k_cache, row_base, dv, kv_q8);
                acc[it] = fma(p, v_val, acc[it] * alpha);
            }
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
        sync_cube();
    }

    let inv_l = select(l_i > 0.0f32, 1.0f32 / l_i, 0.0f32);
    #[unroll]
    for it in 0..4usize {
        let dv = tid + it * cdim;
        if dv < vd {
            out[out_base + dv] = acc[it] * inv_l;
        }
    }
}

/// Generic sparse absorbed-KV FlashMLA kernel supporting arbitrary `k_dim = v_dim + rope_dim <= 1024`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn mla_sparse_flash_attention_generic_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    sinks: &[f32],
    selected_pos: &[u32],
    selected_counts: &[u32],
    out: &mut [f32],
    n_heads: u32,
    k_dim: u32,
    v_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    max_selected: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let nh = n_heads as usize;
    let kd = k_dim as usize;
    let vd = v_dim as usize;
    let q_base = (b * nh + h) * kd;
    let out_base = (b * nh + h) * vd;
    let count = selected_counts[b] as usize;
    let sel_base = b * (max_selected as usize);

    let mut acc = Array::<f32>::new(4usize);
    #[unroll]
    for it in 0..4usize {
        acc[it] = 0.0f32;
    }
    let mut sh_dot = Shared::<[f32]>::new_slice(MAX_PLANES);
    let n_planes = cdim / (PLANE_DIM as usize);

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = 0.0f32;
    if has_sinks {
        m_i = sinks[h];
        l_i = 1.0f32;
    }

    for s in 0..count {
        let t = selected_pos[sel_base + s] as usize;
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base = (phys_blk * (block_size as usize) + slot) * (row_stride_u32 as usize);

        let mut local_dot = 0.0f32;
        let mut d = tid;
        while d < kd {
            let k_val = read_kv_elem(k_cache, row_base, d, kv_q8);
            local_dot += q[q_base + d] * k_val;
            d += cdim;
        }
        let pdot = plane_sum(local_dot);
        if UNIT_POS_PLANE == 0u32 {
            sh_dot[PLANE_POS as usize] = pdot;
        }
        sync_cube();
        let mut full_dot = 0.0f32;
        for pl in 0..n_planes {
            full_dot += sh_dot[pl];
        }
        let score = full_dot * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        #[unroll]
        for it in 0..4usize {
            let dv = tid + it * cdim;
            if dv < vd {
                let v_val = read_kv_elem(k_cache, row_base, dv, kv_q8);
                acc[it] = fma(p, v_val, acc[it] * alpha);
            }
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
        sync_cube();
    }

    let inv_l = select(l_i > 0.0f32, 1.0f32 / l_i, 0.0f32);
    #[unroll]
    for it in 0..4usize {
        let dv = tid + it * cdim;
        if dv < vd {
            out[out_base + dv] = acc[it] * inv_l;
        }
    }
}

/// Dispatch dense/SWA absorbed-KV FlashMLA (`K` `[1, k_dim]`, `V = K[..v_dim]`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_mla_absorbed(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    out: &GpuBuffer,
    split_scratch: Option<&GpuBuffer>,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    k_dim: usize,
    v_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    let has_sinks = cfg.sinks.is_some();
    let sinks_buf = cfg.sinks.unwrap_or(q);
    let max_vis = if cfg.window_size > 0 {
        cfg.window_size.min(pos_start + batch)
    } else {
        pos_start + batch
    };
    if dev.profile.plane_dim == 32 && k_dim == 576 && v_dim == 512 && n_heads.is_multiple_of(4) {
        let use_split = (1..=4).contains(&batch) && max_vis >= 64;
        if use_split {
            let split_kv = 16usize;
            let needed = batch * n_heads * split_kv * (v_dim + 2);
            let owned;
            let split_buf = match split_scratch {
                Some(sb) if sb.len >= needed => sb,
                _ => {
                    owned = dev.empty_f32(needed);
                    &owned
                }
            };
            unsafe {
                mla_flash_attention_576_split_kv_gqa4_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static((n_heads / 4) as u32, split_kv as u32, batch as u32),
                    CubeDim::new_1d(32),
                    q.as_arg(),
                    block_table.as_arg(),
                    k_cache.as_arg(),
                    sinks_buf.as_arg(),
                    split_buf.as_arg(),
                    pos_start as u32,
                    n_heads as u32,
                    block_size as u32,
                    row_stride_u32 as u32,
                    cfg.window_size as u32,
                    cfg.scale,
                    has_sinks,
                    kv_q8,
                    split_kv as u32,
                    false,
                );
                flash_attention_split_reduce_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, batch as u32, 1),
                    CubeDim::new_1d(32),
                    split_buf.as_arg(),
                    out.as_arg(),
                    n_heads as u32,
                    v_dim as u32,
                    4,
                    split_kv as u32,
                );
            }
            dev.record_launch();
            dev.record_launch();
        } else {
            unsafe {
                mla_flash_attention_576_split_kv_gqa4_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static((n_heads / 4) as u32, 1, batch as u32),
                    CubeDim::new_1d(32),
                    q.as_arg(),
                    block_table.as_arg(),
                    k_cache.as_arg(),
                    sinks_buf.as_arg(),
                    out.as_arg(),
                    pos_start as u32,
                    n_heads as u32,
                    block_size as u32,
                    row_stride_u32 as u32,
                    cfg.window_size as u32,
                    cfg.scale,
                    has_sinks,
                    kv_q8,
                    1,
                    true,
                );
            }
            dev.record_launch();
        }
        return;
    }

    let p = dev.profile.plane_dim.max(32);
    let desired = (v_dim.max(k_dim) as u32).clamp(p, 256);
    let cube_dim = desired.div_ceil(p).saturating_mul(p).clamp(p, 256);
    unsafe {
        mla_flash_attention_generic_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            sinks_buf.as_arg(),
            out.as_arg(),
            pos_start as u32,
            n_heads as u32,
            k_dim as u32,
            v_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            cfg.window_size as u32,
            cfg.scale,
            has_sinks,
            kv_q8,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn vha_head_mix_kernel(
    x: &[f32],
    mix_w: &[f32],
    out: &mut [f32],
    out_heads: u32,
    in_heads: u32,
    head_dim: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let oh = out_heads as usize;
    let ih = in_heads as usize;
    let hd = head_dim as usize;

    let mut d = tid;
    while d < hd {
        let mut acc = 0.0f32;
        for g in 0..ih {
            acc += mix_w[h * ih + g] * x[(b * ih + g) * hd + d];
        }
        out[(b * oh + h) * hd + d] = acc;
        d += cdim;
    }
}

/// Dispatch sparse absorbed-KV FlashMLA over `(selected_pos, selected_counts)`.
#[allow(clippy::too_many_arguments)]
pub fn sparse_flash_attention_mla_absorbed(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    selected_pos: &GpuBuffer,
    selected_counts: &GpuBuffer,
    out: &GpuBuffer,
    split_scratch: Option<&GpuBuffer>,
    batch: usize,
    n_heads: usize,
    k_dim: usize,
    v_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    max_selected: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    let has_sinks = cfg.sinks.is_some();
    let sinks_buf = cfg.sinks.unwrap_or(q);
    if dev.profile.plane_dim == 32 && k_dim == 576 && v_dim == 512 && n_heads.is_multiple_of(4) {
        let use_split = (1..=4).contains(&batch) && max_selected >= 64;
        if use_split {
            let split_kv = 16usize;
            let needed = batch * n_heads * split_kv * (v_dim + 2);
            let owned;
            let split_buf = match split_scratch {
                Some(sb) if sb.len >= needed => sb,
                _ => {
                    owned = dev.empty_f32(needed);
                    &owned
                }
            };
            unsafe {
                mla_sparse_flash_attention_576_split_kv_gqa4_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static((n_heads / 4) as u32, split_kv as u32, batch as u32),
                    CubeDim::new_1d(32),
                    q.as_arg(),
                    block_table.as_arg(),
                    k_cache.as_arg(),
                    sinks_buf.as_arg(),
                    selected_pos.as_arg(),
                    selected_counts.as_arg(),
                    split_buf.as_arg(),
                    n_heads as u32,
                    block_size as u32,
                    row_stride_u32 as u32,
                    max_selected as u32,
                    cfg.scale,
                    has_sinks,
                    kv_q8,
                    split_kv as u32,
                    false,
                );
                flash_attention_split_reduce_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, batch as u32, 1),
                    CubeDim::new_1d(32),
                    split_buf.as_arg(),
                    out.as_arg(),
                    n_heads as u32,
                    v_dim as u32,
                    4,
                    split_kv as u32,
                );
            }
            dev.record_launch();
            dev.record_launch();
        } else {
            unsafe {
                mla_sparse_flash_attention_576_split_kv_gqa4_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static((n_heads / 4) as u32, 1, batch as u32),
                    CubeDim::new_1d(32),
                    q.as_arg(),
                    block_table.as_arg(),
                    k_cache.as_arg(),
                    sinks_buf.as_arg(),
                    selected_pos.as_arg(),
                    selected_counts.as_arg(),
                    out.as_arg(),
                    n_heads as u32,
                    block_size as u32,
                    row_stride_u32 as u32,
                    max_selected as u32,
                    cfg.scale,
                    has_sinks,
                    kv_q8,
                    1,
                    true,
                );
            }
            dev.record_launch();
        }
        return;
    }

    let p = dev.profile.plane_dim.max(32);
    let desired = (v_dim.max(k_dim) as u32).clamp(p, 256);
    let cube_dim = desired.div_ceil(p).saturating_mul(p).clamp(p, 256);
    unsafe {
        mla_sparse_flash_attention_generic_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            sinks_buf.as_arg(),
            selected_pos.as_arg(),
            selected_counts.as_arg(),
            out.as_arg(),
            n_heads as u32,
            k_dim as u32,
            v_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            max_selected as u32,
            cfg.scale,
            has_sinks,
            kv_q8,
        );
    }
    dev.record_launch();
}

/// Mix attention heads along the head axis (`ERNIE 5.5` VHA):
/// `out[b, h, d] = sum_{g=0..in_heads} mix_w[h, g] * x[b, g, d]`.
#[allow(clippy::too_many_arguments)]
pub fn vha_head_mix(
    dev: &UmaDevice,
    x: &GpuBuffer,
    mix_w: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    out_heads: usize,
    in_heads: usize,
    head_dim: usize,
) {
    if batch == 0 || out_heads == 0 || in_heads == 0 || head_dim == 0 {
        return;
    }
    let cube_dim = (head_dim as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        vha_head_mix_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, out_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            x.as_arg(),
            mix_w.as_arg(),
            out.as_arg(),
            out_heads as u32,
            in_heads as u32,
            head_dim as u32,
        );
    }
    dev.record_launch();
}
