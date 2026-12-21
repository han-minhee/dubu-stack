use crate::backend::{GpuBuffer, UmaDevice};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

use super::*;

/// Shared-memory footprint (bytes) required by `bidirectional_flash_attn_wmma_w32_kernel`.
#[inline]
pub(crate) const fn wmma_bidir_attn_required_lds(head_dim: usize) -> usize {
    match head_dim {
        64 => 14 * 1024,
        128 => 24 * 1024,
        _ => usize::MAX,
    }
}

/// Tiled Wave32 hardware WMMA (`16×16×16` `f16 -> f32`) non-causal bidirectional FlashAttention-2
/// for DiT self-attention and cross-attention over contiguous `[seq, heads, head_dim]` tensors.
///
/// Supports MHA and GQA (`n_heads % n_kv_heads == 0`) with `head_dim` in `{64, 128}`
/// (`Br = 16, Bc = 32, CubeDim = 128`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn bidirectional_flash_attn_wmma_w32_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    m_q: u32,
    m_kv: u32,
    n_heads: u32,
    n_kv_heads: u32,
    scale: f32,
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
    let mq = m_q as usize;
    let mkv = m_kv as usize;
    let q_stride = comptime!(hd_c + 8usize);
    let n_slabs = comptime!(hd_c / 64usize);

    let mut sh_q = Shared::<[f16]>::new_slice(comptime!(16usize * (hd_c + 8usize)));
    // Reused as K[32 × 72] during Q@K^T and V^T[64 × 36] during P@V per 64-col slab.
    let mut sh_kv = Shared::<[f16]>::new_slice(64usize * 36usize);
    let mut sh_o = Shared::<[f32]>::new_slice(comptime!(16usize * hd_c));
    let mut sh_s = Shared::<[f32]>::new_slice(16usize * 32usize);
    let mut sh_p = Shared::<[f16]>::new_slice(16usize * 32usize);
    let mut sh_tmp = Shared::<[f32]>::new_slice(4usize * 256usize);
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
        sh_q[qr * q_stride + qd] = if gb < mq {
            f16::cast_from(q[(gb * nh + h) * hd_c + qd])
        } else {
            f16::new(0.0f32)
        };
        sh_o[idx] = 0.0f32;
    }
    if tid < 16usize {
        sh_m[tid] = f32::new(-1.0e30_f32);
        sh_l[tid] = 0.0f32;
    }
    sync_cube();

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

    let tk = tid / 4usize;
    let d_loc = (tid % 4usize) * 16usize;

    let mut t_base = 0usize;
    while t_base < mkv {
        let t_idx = t_base + tk;
        let k_valid = t_idx < mkv;
        let kv_row = (t_idx * nkv + kv_h) * hd_c;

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

        #[unroll]
        for slab in 0..n_slabs {
            if k_valid {
                let g_base = kv_row + slab * 64usize + d_loc;
                #[unroll]
                for ei in 0..16usize {
                    sh_kv[tk * 72usize + d_loc + ei] = f16::cast_from(k[g_base + ei]);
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

        // Parallel 8-lane-per-row online softmax across 16 query rows (non-causal).
        {
            let row = tid / 8usize;
            let c_g = tid % 8usize;
            let j_base = c_g * 4usize;
            let row_valid = (b_base + row) < mq;

            let s_row = row * 32usize + j_base;
            let k0 = t_base + j_base;
            let ok0 = row_valid && (k0 < mkv);
            let ok1 = row_valid && (k0 + 1usize < mkv);
            let ok2 = row_valid && (k0 + 2usize < mkv);
            let ok3 = row_valid && (k0 + 3usize < mkv);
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
            let alpha = select(m_old > -1.0e29_f32, f32::exp(m_old - m_new), 0.0f32);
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

        #[unroll]
        for e in 0..q_iters {
            let idx = e * 128usize + tid;
            let qr = idx / hd_c;
            sh_o[idx] = sh_o[idx] * sh_alpha[qr];
        }
        sync_cube();

        #[unroll]
        for slab in 0..n_slabs {
            if k_valid {
                let g_base = kv_row + slab * 64usize + d_loc;
                #[unroll]
                for ei in 0..16usize {
                    sh_kv[(d_loc + ei) * 36usize + tk] = f16::cast_from(v[g_base + ei]);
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

    #[unroll]
    for e in 0..q_iters {
        let idx = e * 128usize + tid;
        let qr = idx / hd_c;
        let qd = idx % hd_c;
        let gb = b_base + qr;
        if gb < mq {
            let l_val = sh_l[qr];
            out[(gb * nh + h) * hd_c + qd] = select(l_val > 0.0f32, sh_o[idx] / l_val, 0.0f32);
        }
    }
}

/// Portable shared-memory online-softmax bidirectional FlashAttention-2 fallback
/// for `wgpu`, Metal, and non-WMMA targets (`CubeDim = 128`, 1 query row per cube).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn bidirectional_flash_attn_f32_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    m_q: u32,
    m_kv: u32,
    n_heads: u32,
    n_kv_heads: u32,
    scale: f32,
    #[comptime] hd_c: usize,
) {
    let tid = UNIT_POS_X as usize;
    let q_idx = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let mq = m_q as usize;
    let mkv = m_kv as usize;
    if q_idx >= mq {
        terminate!();
    }

    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let q_base = (q_idx * nh + h) * hd_c;

    let mut sh_q = Shared::<[f32]>::new_slice(hd_c);
    let mut sh_o = Shared::<[f32]>::new_slice(hd_c);
    let mut sh_k = Shared::<[f32]>::new_slice(comptime!(8usize * hd_c));
    let mut sh_v = Shared::<[f32]>::new_slice(comptime!(8usize * hd_c));
    let mut sh_planes = Shared::<[f32]>::new_slice(MAX_PLANES);

    let d_per_t = comptime!(hd_c / 128usize);
    if comptime!(hd_c >= 128usize) {
        #[unroll]
        for e in 0..d_per_t {
            let d = tid + e * 128usize;
            sh_q[d] = q[q_base + d];
            sh_o[d] = 0.0f32;
        }
    } else if tid < hd_c {
        sh_q[tid] = q[q_base + tid];
        sh_o[tid] = 0.0f32;
    }
    sync_cube();

    let n_planes = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let mut m_running = f32::new(-1.0e30_f32);
    let mut l_running = 0.0f32;

    let tile_elems = comptime!(8usize * hd_c);
    let load_iters = comptime!(tile_elems.div_ceil(128usize));

    let mut t_base = 0usize;
    while t_base < mkv {
        #[unroll]
        for e in 0..load_iters {
            let idx = tid + e * 128usize;
            if idx < tile_elems {
                let r = idx / hd_c;
                let d = idx % hd_c;
                let tk = t_base + r;
                if tk < mkv {
                    let g = (tk * nkv + kv_h) * hd_c + d;
                    sh_k[idx] = k[g];
                    sh_v[idx] = v[g];
                } else {
                    sh_k[idx] = 0.0f32;
                    sh_v[idx] = 0.0f32;
                }
            }
        }
        sync_cube();

        for r in 0..8usize {
            let tk = t_base + r;
            if tk < mkv {
                let row_off = r * hd_c;
                let mut local_dot = 0.0f32;
                if comptime!(hd_c >= 128usize) {
                    #[unroll]
                    for e in 0..d_per_t {
                        let d = tid + e * 128usize;
                        local_dot += sh_q[d] * sh_k[row_off + d];
                    }
                } else if tid < hd_c {
                    local_dot = sh_q[tid] * sh_k[row_off + tid];
                }
                let score = cube_dot_reduce(local_dot, &mut sh_planes, n_planes) * scale;
                let m_new = f32::max(m_running, score);
                let alpha = select(m_running > -1.0e29_f32, f32::exp(m_running - m_new), 0.0f32);
                let p_w = f32::exp(score - m_new);
                if comptime!(hd_c >= 128usize) {
                    #[unroll]
                    for e in 0..d_per_t {
                        let d = tid + e * 128usize;
                        sh_o[d] = fma(p_w, sh_v[row_off + d], sh_o[d] * alpha);
                    }
                } else if tid < hd_c {
                    sh_o[tid] = fma(p_w, sh_v[row_off + tid], sh_o[tid] * alpha);
                }
                l_running = l_running * alpha + p_w;
                m_running = m_new;
            }
        }
        sync_cube();
        t_base += 8usize;
    }

    let inv_l = select(l_running > 0.0f32, 1.0f32 / l_running, 0.0f32);
    if comptime!(hd_c >= 128usize) {
        #[unroll]
        for e in 0..d_per_t {
            let d = tid + e * 128usize;
            out[q_base + d] = sh_o[d] * inv_l;
        }
    } else if tid < hd_c {
        out[q_base + tid] = sh_o[tid] * inv_l;
    }
}

/// Non-causal bidirectional FlashAttention-2 over contiguous `[seq, heads, head_dim]` `f32` buffers.
///
/// Supports MHA and GQA (`n_heads % n_kv_heads == 0`) with `head_dim` in `{64, 128}`.
/// Dispatches the Wave32 `16×16×16` WMMA kernel on capable HIP/ROCm targets (`m_q >= 16`)
/// and falls back to the portable online-softmax F32 kernel on `wgpu` and Metal.
#[allow(clippy::too_many_arguments)]
pub fn bidirectional_flash_attention(
    dev: &UmaDevice,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    out: &GpuBuffer,
    m_q: usize,
    m_kv: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) {
    assert!(
        head_dim == 64 || head_dim == 128,
        "bidirectional_flash_attention supports head_dim 64 or 128, got {head_dim}"
    );
    assert!(
        n_heads.is_multiple_of(n_kv_heads),
        "n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"
    );
    if m_q == 0 || m_kv == 0 || n_heads == 0 {
        return;
    }

    #[cfg(all(feature = "hip", target_os = "linux"))]
    if m_q >= 16
        && crate::hiprtc::try_bidirectional_flash_attention(
            dev, q, k, v, out, m_q, m_kv, n_heads, n_kv_heads, head_dim, scale,
        )
    {
        return;
    }

    let prof_plane_dim = dev.profile.plane_dim;
    let use_wmma = prof_plane_dim == 32
        && dev.supports_cmma_f16_f32
        && dev.profile.max_shared_mem_bytes >= wmma_bidir_attn_required_lds(head_dim)
        && m_q >= 16;

    if use_wmma {
        let x_cubes = m_q.div_ceil(16) as u32;
        unsafe {
            bidirectional_flash_attn_wmma_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(x_cubes, n_heads as u32, 1),
                CubeDim::new_1d(128),
                q.as_arg(),
                k.as_arg(),
                v.as_arg(),
                out.as_arg(),
                m_q as u32,
                m_kv as u32,
                n_heads as u32,
                n_kv_heads as u32,
                scale,
                head_dim,
            );
        }
        dev.record_launch();
        return;
    }

    unsafe {
        bidirectional_flash_attn_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(m_q as u32, n_heads as u32, 1),
            CubeDim::new_1d(128),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            out.as_arg(),
            m_q as u32,
            m_kv as u32,
            n_heads as u32,
            n_kv_heads as u32,
            scale,
            head_dim,
        );
    }
    dev.record_launch();
}
