use super::super::*;
use super::{dequant_uprog24_half_magic, pack_f32_v4, store_uprog_col4, u4_to_f32_unsigned_magic};
use crate::kernels::backend::{Device, GpuBuffer};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

/// Shared-memory `64×64` `dp4a` prefill GEMM for `U_PROG24` (`4.25 bpw`) consuming pre-FWHT `Q8_1` input.
/// Eliminates FP32 weight dequantization on non-WMMA `dp4a` iGPUs (e.g. Intel Xe3 `wgpu-vulkan`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(crate) fn gemm_uprog24_full_q8_1_dp4a_64x64_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_qs: &[u32],
    x_scales: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let ty = tid / 16usize;
    let tx = tid % 16usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;
    let b_base = (CUBE_POS_Y as usize) * 64usize;

    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let x_words_per_row = bpr * 8usize;
    let ones = 0x0101_0101i32;

    let mut sh_xq = Shared::<[u32]>::new_slice(576usize);
    let mut sh_wq = Shared::<[u32]>::new_slice(576usize);
    let mut sh_xd = Shared::<[f32]>::new_slice(64usize);
    let mut sh_xsum = Shared::<[f32]>::new_slice(64usize);
    let mut sh_wd = Shared::<[f32]>::new_slice(64usize);

    let mut acc00 = 0.0f32;
    let mut acc01 = 0.0f32;
    let mut acc02 = 0.0f32;
    let mut acc03 = 0.0f32;
    let mut acc10 = 0.0f32;
    let mut acc11 = 0.0f32;
    let mut acc12 = 0.0f32;
    let mut acc13 = 0.0f32;
    let mut acc20 = 0.0f32;
    let mut acc21 = 0.0f32;
    let mut acc22 = 0.0f32;
    let mut acc23 = 0.0f32;
    let mut acc30 = 0.0f32;
    let mut acc31 = 0.0f32;
    let mut acc32 = 0.0f32;
    let mut acc33 = 0.0f32;

    let row_load = tid / 8usize;
    let kw_load = tid % 8usize;
    let w_row = tid / 4usize;
    let w_sub = tid % 4usize;
    let w_half = w_sub / 2usize;
    let w_part = w_sub % 2usize;
    let gr_w = r_base + w_row;
    let w_valid = gr_w < rows_u;
    let w_sh_bits = (w_part * 16usize) as u32;
    let wq_dst = w_row * 9usize + w_half * 4usize + w_part * 2usize;

    for blk in 0..bpr {
        let blk_w = blk * 8usize + kw_load;
        let gb0 = b_base + row_load;
        let gb1 = gb0 + 32usize;
        let xw0 = if gb0 < batch_u {
            x_qs[gb0 * x_words_per_row + blk_w]
        } else {
            0u32
        };
        let xw1 = if gb1 < batch_u {
            x_qs[gb1 * x_words_per_row + blk_w]
        } else {
            0u32
        };
        sh_xq[row_load * 9usize + kw_load] = xw0;
        sh_xq[(row_load + 32usize) * 9usize + kw_load] = xw1;

        let mut s0 = dp4a(ones, i32::reinterpret(xw0), 0i32);
        s0 += plane_shuffle_xor(s0, 1u32);
        s0 += plane_shuffle_xor(s0, 2u32);
        s0 += plane_shuffle_xor(s0, 4u32);
        if kw_load == 0usize {
            sh_xsum[row_load] = 7.5f32 * f32::cast_from(s0);
        }
        let mut s1 = dp4a(ones, i32::reinterpret(xw1), 0i32);
        s1 += plane_shuffle_xor(s1, 1u32);
        s1 += plane_shuffle_xor(s1, 2u32);
        s1 += plane_shuffle_xor(s1, 4u32);
        if kw_load == 0usize {
            sh_xsum[row_load + 32usize] = 7.5f32 * f32::cast_from(s1);
        }

        let (hh, ll) = if w_valid {
            let w_idx = (gr_w * bpr + blk) * 2usize + w_half;
            (plane_hi[w_idx], plane_lo[w_idx])
        } else {
            (0u32, 0u32)
        };
        sh_wq[wq_dst] = u32::reinterpret(uprog24_u8x4(hh >> w_sh_bits, ll >> w_sh_bits));
        sh_wq[wq_dst + 1usize] = u32::reinterpret(uprog24_u8x4(
            hh >> (w_sh_bits + 8u32),
            ll >> (w_sh_bits + 8u32),
        ));

        if tid < 64usize {
            let gb = b_base + tid;
            let gr = r_base + tid;
            sh_xd[tid] = if gb < batch_u {
                x_scales[gb * bpr + blk]
            } else {
                0.0f32
            };
            sh_wd[tid] = if gr < rows_u {
                let rq = gr / 4usize;
                let sc_sh = ((gr % 4usize) * 8usize) as u32;
                unpack_ue5m3(scales[rq * bpr + blk] >> sc_sh)
            } else {
                0.0f32
            };
        }
        sync_cube();

        let mut q00 = 0i32;
        let mut q01 = 0i32;
        let mut q02 = 0i32;
        let mut q03 = 0i32;
        let mut q10 = 0i32;
        let mut q11 = 0i32;
        let mut q12 = 0i32;
        let mut q13 = 0i32;
        let mut q20 = 0i32;
        let mut q21 = 0i32;
        let mut q22 = 0i32;
        let mut q23 = 0i32;
        let mut q30 = 0i32;
        let mut q31 = 0i32;
        let mut q32 = 0i32;
        let mut q33 = 0i32;
        let x_row0 = ty * 4usize;
        let w_row0 = tx * 4usize;
        #[unroll]
        for k_w in 0..8usize {
            let x0 = i32::reinterpret(sh_xq[x_row0 * 9usize + k_w]);
            let x1 = i32::reinterpret(sh_xq[(x_row0 + 1usize) * 9usize + k_w]);
            let x2 = i32::reinterpret(sh_xq[(x_row0 + 2usize) * 9usize + k_w]);
            let x3 = i32::reinterpret(sh_xq[(x_row0 + 3usize) * 9usize + k_w]);

            let w0 = i32::reinterpret(sh_wq[w_row0 * 9usize + k_w]);
            let w1 = i32::reinterpret(sh_wq[(w_row0 + 1usize) * 9usize + k_w]);
            let w2 = i32::reinterpret(sh_wq[(w_row0 + 2usize) * 9usize + k_w]);
            let w3 = i32::reinterpret(sh_wq[(w_row0 + 3usize) * 9usize + k_w]);

            q00 = dp4a(x0, w0, q00);
            q01 = dp4a(x0, w1, q01);
            q02 = dp4a(x0, w2, q02);
            q03 = dp4a(x0, w3, q03);

            q10 = dp4a(x1, w0, q10);
            q11 = dp4a(x1, w1, q11);
            q12 = dp4a(x1, w2, q12);
            q13 = dp4a(x1, w3, q13);

            q20 = dp4a(x2, w0, q20);
            q21 = dp4a(x2, w1, q21);
            q22 = dp4a(x2, w2, q22);
            q23 = dp4a(x2, w3, q23);

            q30 = dp4a(x3, w0, q30);
            q31 = dp4a(x3, w1, q31);
            q32 = dp4a(x3, w2, q32);
            q33 = dp4a(x3, w3, q33);
        }

        let dw0 = sh_wd[w_row0];
        let dw1 = sh_wd[w_row0 + 1usize];
        let dw2 = sh_wd[w_row0 + 2usize];
        let dw3 = sh_wd[w_row0 + 3usize];

        let dx0 = sh_xd[x_row0];
        let xs0 = sh_xsum[x_row0];
        acc00 = fma(f32::cast_from(q00) - xs0, dx0 * dw0, acc00);
        acc01 = fma(f32::cast_from(q01) - xs0, dx0 * dw1, acc01);
        acc02 = fma(f32::cast_from(q02) - xs0, dx0 * dw2, acc02);
        acc03 = fma(f32::cast_from(q03) - xs0, dx0 * dw3, acc03);

        let dx1 = sh_xd[x_row0 + 1usize];
        let xs1 = sh_xsum[x_row0 + 1usize];
        acc10 = fma(f32::cast_from(q10) - xs1, dx1 * dw0, acc10);
        acc11 = fma(f32::cast_from(q11) - xs1, dx1 * dw1, acc11);
        acc12 = fma(f32::cast_from(q12) - xs1, dx1 * dw2, acc12);
        acc13 = fma(f32::cast_from(q13) - xs1, dx1 * dw3, acc13);

        let dx2 = sh_xd[x_row0 + 2usize];
        let xs2 = sh_xsum[x_row0 + 2usize];
        acc20 = fma(f32::cast_from(q20) - xs2, dx2 * dw0, acc20);
        acc21 = fma(f32::cast_from(q21) - xs2, dx2 * dw1, acc21);
        acc22 = fma(f32::cast_from(q22) - xs2, dx2 * dw2, acc22);
        acc23 = fma(f32::cast_from(q23) - xs2, dx2 * dw3, acc23);

        let dx3 = sh_xd[x_row0 + 3usize];
        let xs3 = sh_xsum[x_row0 + 3usize];
        acc30 = fma(f32::cast_from(q30) - xs3, dx3 * dw0, acc30);
        acc31 = fma(f32::cast_from(q31) - xs3, dx3 * dw1, acc31);
        acc32 = fma(f32::cast_from(q32) - xs3, dx3 * dw2, acc32);
        acc33 = fma(f32::cast_from(q33) - xs3, dx3 * dw3, acc33);
        sync_cube();
    }

    let gm0 = b_base + ty * 4usize;
    let gn0 = r_base + tx * 4usize;
    if gm0 < batch_u {
        let off = gm0 * rows_u + gn0;
        if gn0 < rows_u {
            out[off] = acc00;
        }
        if gn0 + 1usize < rows_u {
            out[off + 1usize] = acc01;
        }
        if gn0 + 2usize < rows_u {
            out[off + 2usize] = acc02;
        }
        if gn0 + 3usize < rows_u {
            out[off + 3usize] = acc03;
        }
    }
    if gm0 + 1usize < batch_u {
        let off = (gm0 + 1usize) * rows_u + gn0;
        if gn0 < rows_u {
            out[off] = acc10;
        }
        if gn0 + 1usize < rows_u {
            out[off + 1usize] = acc11;
        }
        if gn0 + 2usize < rows_u {
            out[off + 2usize] = acc12;
        }
        if gn0 + 3usize < rows_u {
            out[off + 3usize] = acc13;
        }
    }
    if gm0 + 2usize < batch_u {
        let off = (gm0 + 2usize) * rows_u + gn0;
        if gn0 < rows_u {
            out[off] = acc20;
        }
        if gn0 + 1usize < rows_u {
            out[off + 1usize] = acc21;
        }
        if gn0 + 2usize < rows_u {
            out[off + 2usize] = acc22;
        }
        if gn0 + 3usize < rows_u {
            out[off + 3usize] = acc23;
        }
    }
    if gm0 + 3usize < batch_u {
        let off = (gm0 + 3usize) * rows_u + gn0;
        if gn0 < rows_u {
            out[off] = acc30;
        }
        if gn0 + 1usize < rows_u {
            out[off + 1usize] = acc31;
        }
        if gn0 + 2usize < rows_u {
            out[off + 2usize] = acc32;
        }
        if gn0 + 3usize < rows_u {
            out[off + 3usize] = acc33;
        }
    }
}
/// High-throughput `64x64x32` `vec4`-shared F32 register-tiled UPROG24 prefill GEMM (`4x8` tile, `CubeDim = 128`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(crate) fn gemm_uprog24_full_tiled_f32_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
) {
    let tid = UNIT_POS_X as usize;
    let t_base = (CUBE_POS_Y as usize) * 64usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut buf_x = Shared::<[Vector<f32, Const<4>>]>::new_slice(512usize);
    let mut buf_w = Shared::<[Vector<f32, Const<4>>]>::new_slice(512usize);

    let mut c0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c4 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c5 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c6 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c7 = Vector::<f32, Const<4>>::new(0.0f32);

    let th_r = tid % 16usize;
    let th_c = tid / 16usize;
    let bg0 = th_c * 2usize;
    let bg1 = bg0 + 1usize;

    let mg = tid / 4usize;
    let kc = tid % 4usize;
    let gm0 = r_base + mg * 4usize;
    let gm1 = gm0 + 1usize;
    let gm2 = gm0 + 2usize;
    let gm3 = gm0 + 3usize;
    let v0 = gm0 < rows_u;
    let v1 = gm1 < rows_u;
    let v2 = gm2 < rows_u;
    let v3 = gm3 < rows_u;
    let rq = gm0 / 4usize;
    let w_half = kc / 2usize;
    let w_sub_sh = ((kc % 2usize) * 16usize) as u32;

    let lt = tid % 64usize;
    let l_bg = lt / 4usize;
    let l_kc = lt % 4usize;
    let gt0 = t_base + l_bg * 4usize;
    let gt1 = gt0 + 1usize;
    let gt2 = gt0 + 2usize;
    let gt3 = gt0 + 3usize;

    let mut b_idx = 0usize;
    while b_idx < bpr {
        if tid < 64usize {
            let sw = if v0 { scales[rq * bpr + b_idx] } else { 0u32 };
            let s_vec = pack_f32_v4(
                if v0 { unpack_ue5m3(sw) } else { 0.0f32 },
                if v1 { unpack_ue5m3(sw >> 8u32) } else { 0.0f32 },
                if v2 {
                    unpack_ue5m3(sw >> 16u32)
                } else {
                    0.0f32
                },
                if v3 {
                    unpack_ue5m3(sw >> 24u32)
                } else {
                    0.0f32
                },
            );
            let bias_vec = s_vec * Vector::new(-7.5f32);
            let bp_off = b_idx * 2usize + w_half;
            let hv0 = if v0 {
                plane_hi[gm0 * bpr * 2usize + bp_off]
            } else {
                0u32
            };
            let lv0 = if v0 {
                plane_lo[gm0 * bpr * 2usize + bp_off]
            } else {
                0u32
            };
            let hv1 = if v1 {
                plane_hi[gm1 * bpr * 2usize + bp_off]
            } else {
                0u32
            };
            let lv1 = if v1 {
                plane_lo[gm1 * bpr * 2usize + bp_off]
            } else {
                0u32
            };
            let hv2 = if v2 {
                plane_hi[gm2 * bpr * 2usize + bp_off]
            } else {
                0u32
            };
            let lv2 = if v2 {
                plane_lo[gm2 * bpr * 2usize + bp_off]
            } else {
                0u32
            };
            let hv3 = if v3 {
                plane_hi[gm3 * bpr * 2usize + bp_off]
            } else {
                0u32
            };
            let lv3 = if v3 {
                plane_lo[gm3 * bpr * 2usize + bp_off]
            } else {
                0u32
            };

            let k_base = kc * 8usize;
            #[unroll]
            for i in 0..8usize {
                let sh = w_sub_sh + (i * 2usize) as u32;
                let q0 = (((hv0 >> sh) & 3u32) << 2u32) | ((lv0 >> sh) & 3u32);
                let q1 = (((hv1 >> sh) & 3u32) << 2u32) | ((lv1 >> sh) & 3u32);
                let q2 = (((hv2 >> sh) & 3u32) << 2u32) | ((lv2 >> sh) & 3u32);
                let q3 = (((hv3 >> sh) & 3u32) << 2u32) | ((lv3 >> sh) & 3u32);
                let qv = pack_f32_v4(
                    u4_to_f32_unsigned_magic(q0),
                    u4_to_f32_unsigned_magic(q1),
                    u4_to_f32_unsigned_magic(q2),
                    u4_to_f32_unsigned_magic(q3),
                );
                buf_w[(k_base + i) * 16usize + mg] = fma(qv, s_vec, bias_vec);
            }
        } else {
            let kv_base = b_idx * 8usize + l_kc * 2usize;
            let sh_k_base = l_kc * 8usize;
            #[unroll]
            for sub in 0..2usize {
                let kv = kv_base + sub;
                let x0 = if gt0 < batch_u {
                    x_rot[gt0 * vec4_cols + kv]
                } else {
                    Vector::new(0.0f32)
                };
                let x1 = if gt1 < batch_u {
                    x_rot[gt1 * vec4_cols + kv]
                } else {
                    Vector::new(0.0f32)
                };
                let x2 = if gt2 < batch_u {
                    x_rot[gt2 * vec4_cols + kv]
                } else {
                    Vector::new(0.0f32)
                };
                let x3 = if gt3 < batch_u {
                    x_rot[gt3 * vec4_cols + kv]
                } else {
                    Vector::new(0.0f32)
                };
                #[unroll]
                for j in 0..4usize {
                    let kk = sh_k_base + sub * 4usize + j;
                    buf_x[kk * 16usize + l_bg] =
                        pack_f32_v4(x0.extract(j), x1.extract(j), x2.extract(j), x3.extract(j));
                }
            }
        }
        sync_cube();

        let mut k = 0usize;
        while k < 32usize {
            #[unroll]
            for dk in 0..4usize {
                let kk = k + dk;
                let wv = buf_w[kk * 16usize + th_r];
                let x0 = buf_x[kk * 16usize + bg0];
                let x1 = buf_x[kk * 16usize + bg1];
                c0 = fma(wv, Vector::new(x0.extract(0usize)), c0);
                c1 = fma(wv, Vector::new(x0.extract(1usize)), c1);
                c2 = fma(wv, Vector::new(x0.extract(2usize)), c2);
                c3 = fma(wv, Vector::new(x0.extract(3usize)), c3);
                c4 = fma(wv, Vector::new(x1.extract(0usize)), c4);
                c5 = fma(wv, Vector::new(x1.extract(1usize)), c5);
                c6 = fma(wv, Vector::new(x1.extract(2usize)), c6);
                c7 = fma(wv, Vector::new(x1.extract(3usize)), c7);
            }
            k += 4usize;
        }
        sync_cube();
        b_idx += 1usize;
    }

    let g_b0 = t_base + th_c * 8usize;
    let g_m0 = r_base + th_r * 4usize;
    store_uprog_col4(out, g_b0, g_m0, batch_u, rows_u, c0);
    store_uprog_col4(out, g_b0 + 1usize, g_m0, batch_u, rows_u, c1);
    store_uprog_col4(out, g_b0 + 2usize, g_m0, batch_u, rows_u, c2);
    store_uprog_col4(out, g_b0 + 3usize, g_m0, batch_u, rows_u, c3);
    store_uprog_col4(out, g_b0 + 4usize, g_m0, batch_u, rows_u, c4);
    store_uprog_col4(out, g_b0 + 5usize, g_m0, batch_u, rows_u, c5);
    store_uprog_col4(out, g_b0 + 6usize, g_m0, batch_u, rows_u, c6);
    store_uprog_col4(out, g_b0 + 7usize, g_m0, batch_u, rows_u, c7);
}
/// Branchless 256-thread `U_PROG24` `64x32` dequantizer into `sh_w[row * 40 + k]` (`f16`).
#[cube]
#[allow(clippy::too_many_arguments)]
fn load_uprog24_tile_64x32_f16(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    sh_w: &mut Shared<[f16]>,
    blk: usize,
    r_base: usize,
    rows_u: usize,
    bpr: usize,
    tid: usize,
) {
    let w_r = tid / 4usize;
    let w_kc = tid % 4usize;
    let half = w_kc / 2usize;
    let sub_sh = ((w_kc % 2usize) * 16usize) as u32;
    let gr = r_base + w_r;
    let sh_w_off_v4 = w_r * 10usize + w_kc * 2usize;
    let sh_w_v4 = sh_w.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
    if gr < rows_u {
        let rq = gr / 4usize;
        let sc_sh = ((gr & 3usize) * 8usize) as u32;
        let s = unpack_ue5m3(scales[rq * bpr + blk] >> sc_sh);
        let bias = -7.5f32 * s;
        let bp = gr * bpr * 2usize + blk * 2usize + half;
        let hv = plane_hi[bp] >> sub_sh;
        let lv = plane_lo[bp] >> sub_sh;
        #[unroll]
        for q in 0..2usize {
            let mut v = Vector::<f16, Const<4>>::empty();
            #[unroll]
            for j in 0..4usize {
                let sh = ((q * 4usize + j) * 2usize) as u32;
                let qv = (((hv >> sh) & 3u32) << 2u32) | ((lv >> sh) & 3u32);
                v.insert(j, f16::cast_from(fma(u32_to_f32_magic(qv), s, bias)));
            }
            sh_w_v4[sh_w_off_v4 + q] = v;
        }
    } else {
        let z = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));
        sh_w_v4[sh_w_off_v4] = z;
        sh_w_v4[sh_w_off_v4 + 1usize] = z;
    }
}
/// 4-simdgroup (`128t`, `14.5 KiB` shmem) `64x32x64` (`BK=64`) Apple CMMA `8x8x8` kernel for `U_PROG24`.
/// One thread owns one full 32-element block (`vec2<u32>` coalesced loads, zero redundant reads,
/// half barriers vs the 256t `BK=32` kernels).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_full_cmma8_64x32_4sg_bk64_metal_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 32usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let k_pairs = cols_u / 64usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2304usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_out = Shared::<[f32]>::new_slice(256usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c20 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c21 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c30 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c31 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    let w_r = tid / 2usize;
    let w_kc = tid % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let sh_w_off_v4 = w_r * 18usize + w_kc * 8usize;

    for blk_pair in 0..k_pairs {
        crate::kernels::gemm::cmma8_load_x_32x64_128t(
            x_rot, &mut sh_x, tid, blk_pair, b_base, batch_u, vec4_cols, 1.0f32,
        );
        let blk = blk_pair * 2usize + w_kc;
        let sh_w_v4 = sh_w.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
        if row_valid {
            let s = unpack_ue5m3(scales[rq * bpr + blk] >> sc_sh);
            let bias = -7.5f32 * s;
            let bp = gr * bpr + blk;
            let hv = plane_hi[bp];
            let lv = plane_lo[bp];
            #[unroll]
            for half in 0..2usize {
                let h = hv.extract(half);
                let l = lv.extract(half);
                let dst_v4 = sh_w_off_v4 + half * 4usize;
                #[unroll]
                for q in 0..4usize {
                    let mut v = Vector::<f16, Const<4>>::empty();
                    #[unroll]
                    for j in 0..4usize {
                        let sh = ((q * 4usize + j) * 2usize) as u32;
                        let qv = (((h >> sh) & 3u32) << 2u32) | ((l >> sh) & 3u32);
                        v.insert(
                            j,
                            f16::cast_from(fma(u4_to_f32_unsigned_magic(qv), s, bias)),
                        );
                    }
                    sh_w_v4[dst_v4 + q] = v;
                }
            }
        } else {
            let z = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));
            #[unroll]
            for q in 0..8usize {
                sh_w_v4[sh_w_off_v4 + q] = z;
            }
        }
        sync_cube();
        crate::kernels::gemm::cmma8_64x32_4sg_step_bk64(
            &sh_x, &sh_w, &c00, &c01, &c10, &c11, &c20, &c21, &c30, &c31, p,
        );
        sync_cube();
    }
    crate::kernels::gemm::store_cmma8_64x64_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        &c20,
        &c21,
        &c30,
        &c31,
        p,
        lane,
        b_base,
        r_base + p * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}
/// Wave32 `64x64x32` Apple CMMA `8x8x8` kernel for `U_PROG24` weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_full_cmma8_64x64_metal_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_out = Shared::<[f32]>::new_slice(512usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c20 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c21 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c30 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c31 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    for blk in 0..bpr {
        crate::kernels::gemm::cmma8_load_x_64x32(
            x_rot, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32,
        );
        load_uprog24_tile_64x32_f16(
            plane_hi, plane_lo, scales, &mut sh_w, blk, r_base, rows_u, bpr, tid,
        );
        sync_cube();
        crate::kernels::gemm::cmma8_64x64_step_bk32(
            &sh_x,
            &sh_w,
            &c00,
            &c01,
            &c10,
            &c11,
            &c20,
            &c21,
            &c30,
            &c31,
            p / 4usize,
            p % 4usize,
        );
        sync_cube();
    }
    crate::kernels::gemm::store_cmma8_64x64_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        &c20,
        &c21,
        &c30,
        &c31,
        p,
        lane,
        b_base + (p / 4usize) * 32usize,
        r_base + (p % 4usize) * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}
/// Wave32 `64x32x32` Apple CMMA `8x8x8` kernel (`CubeDim = 256`, `2x4` warps owning `16x16`)
/// for `U_PROG24` weights at `17 <= batch <= 32`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_full_cmma8_64x32_metal_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;
    let b_base = (CUBE_POS_Y as usize) * 32usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(1280usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_out = Shared::<[f32]>::new_slice(512usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    let wm = p / 4usize;
    let wn = p % 4usize;
    for blk in 0..bpr {
        crate::kernels::gemm::cmma8_load_x_32x32(
            x_rot, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32,
        );
        load_uprog24_tile_64x32_f16(
            plane_hi, plane_lo, scales, &mut sh_w, blk, r_base, rows_u, bpr, tid,
        );
        sync_cube();
        crate::kernels::gemm::cmma8_16x16_step_bk32(
            &sh_x, &sh_w, &c00, &c01, &c10, &c11, wm, wn, 1280usize,
        );
        sync_cube();
    }
    crate::kernels::gemm::store_cmma8_16x16_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        p,
        lane,
        b_base + wm * 16usize,
        r_base + wn * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}
/// Wave32 `64x16x32` Apple CMMA `8x8x8` kernel (`CubeDim = 256`, `1x8` warps owning `16x8`)
/// for `U_PROG24` weights at `9 <= batch <= 16`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_full_cmma8_64x16_metal_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;
    let b_base = (CUBE_POS_Y as usize) * 16usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(640usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_out = Shared::<[f32]>::new_slice(512usize);

    let c0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c1 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    for blk in 0..bpr {
        crate::kernels::gemm::cmma8_load_x_16x32_256t(
            x_rot, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32,
        );
        load_uprog24_tile_64x32_f16(
            plane_hi, plane_lo, scales, &mut sh_w, blk, r_base, rows_u, bpr, tid,
        );
        sync_cube();
        crate::kernels::gemm::cmma8_16x8_step_bk32(&sh_x, &sh_w, &c0, &c1, p);
        sync_cube();
    }
    crate::kernels::gemm::store_cmma8_16x8_tiles(
        &mut sh_out,
        out,
        &c0,
        &c1,
        p,
        lane,
        b_base,
        r_base + p * 8usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}
/// Wave32 `64x8x32` Apple CMMA `8x8x8` kernel (`CubeDim = 256`, `1x8` warps owning `8x8`)
/// for `U_PROG24` weights at `5 <= batch <= 8`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_full_cmma8_64x8_metal_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;
    let b_base = (CUBE_POS_Y as usize) * 8usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(320usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_out = Shared::<[f32]>::new_slice(512usize);

    let c0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    for blk in 0..bpr {
        crate::kernels::gemm::cmma8_load_x_8x32_256t(
            x_rot, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32,
        );
        load_uprog24_tile_64x32_f16(
            plane_hi, plane_lo, scales, &mut sh_w, blk, r_base, rows_u, bpr, tid,
        );
        sync_cube();
        crate::kernels::gemm::cmma8_8x8_step_bk32(&sh_x, &sh_w, &c0, p);
        sync_cube();
    }
    crate::kernels::gemm::store_cmma8_8x8_tile(
        &mut sh_out,
        out,
        &c0,
        p,
        lane,
        b_base,
        r_base + p * 8usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}
#[allow(clippy::too_many_arguments)]
pub fn gemm_uprog24_full_q8_1_dp4a(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    if batch == 0 || rows == 0 {
        return;
    }
    assert!(
        cols.is_multiple_of(32) && dev.supports_native_dp4a,
        "gemm_uprog24_full_q8_1_dp4a requires cols%32==0 and native DP4A"
    );
    let grid_x = rows.div_ceil(64) as u32;
    let grid_y = batch.div_ceil(64) as u32;
    unsafe {
        gemm_uprog24_full_q8_1_dp4a_64x64_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(grid_x, grid_y, 1),
            CubeDim::new_1d(256),
            plane_hi.as_arg(),
            plane_lo.as_arg(),
            scales.as_arg(),
            x_q8_qs.as_arg(),
            x_q8_scales.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}

/// Intel XMX `8x16x16` GEMM (`64x64x32`, `CubeDim = 128`) for `U_PROG24` (`4.25 bpw`) weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_full_xmx_64x64_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane_dim = PLANE_DIM as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = crate::kernels::gemm::zero_xmx_acc();
    let c1 = crate::kernels::gemm::zero_xmx_acc();
    let c2 = crate::kernels::gemm::zero_xmx_acc();
    let c3 = crate::kernels::gemm::zero_xmx_acc();
    let c4 = crate::kernels::gemm::zero_xmx_acc();
    let c5 = crate::kernels::gemm::zero_xmx_acc();
    let c6 = crate::kernels::gemm::zero_xmx_acc();
    let c7 = crate::kernels::gemm::zero_xmx_acc();

    // 128 threads = 64 rows x 2 halves; each half decodes 16 scalar f16 weights.
    let w_r = tid / 2usize;
    let half = tid % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let row_off = gr * bpr * 2usize;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let sh_w_off = w_r * 40usize + half * 16usize;

    for blk in 0..bpr {
        crate::kernels::gemm::cmma_xmx_load_x_64x32(
            x_rot, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32,
        );
        dequant_uprog24_half_magic(
            plane_hi, plane_lo, scales, &mut sh_w, row_valid, row_off, rq, sc_sh, bpr, blk, half,
            sh_w_off,
        );
        sync_cube();
        crate::kernels::gemm::cmma_xmx_step_bk32(
            &sh_x, &sh_w, &c0, &c1, &c2, &c3, &c4, &c5, &c6, &c7, p, n_planes,
        );
        sync_cube();
    }
    crate::kernels::gemm::store_xmx_64x64_tiles(
        &mut sh_out,
        out,
        &c0,
        &c1,
        &c2,
        &c3,
        &c4,
        &c5,
        &c6,
        &c7,
        p,
        n_planes,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
        1.0f32,
    );
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_uprog24_xmx_8x16_slot(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c: &cmma::Matrix<f32>,
    sh_base: usize,
    lane: usize,
    plane_dim: usize,
    m_glob: usize,
    n_glob: usize,
    batch_u: usize,
    rows_u: usize,
) {
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 128usize),
        c,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let mut e = lane;
    while e < 128usize {
        let ot = m_glob + (e / 16usize);
        let orow = n_glob + (e % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + e];
        }
        e += plane_dim;
    }
    sync_plane();
}

/// Intel XMX `8x16x16` discrete-Arc kernel (`BM=64, BN=64, BK=64`, `LDK=64` pad=0, `CubeDim=256`,
/// `20 KiB` SLM) for `U_PROG24` (`cols % 64 == 0`), supporting both SIMD32 (8 planes) and SIMD16 (16 planes).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_full_xmx_64x64_bk64_256t_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] two_m: bool,
) {
    const SH64: usize = 64usize * 64usize;
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane_dim = PLANE_DIM as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(SH64);
    let mut sh_w = Shared::<[f16]>::new_slice(SH64);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = crate::kernels::gemm::zero_xmx_acc();
    let c1 = crate::kernels::gemm::zero_xmx_acc();
    let c2 = crate::kernels::gemm::zero_xmx_acc();
    let c3 = crate::kernels::gemm::zero_xmx_acc();

    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let x_kv = tid % 16usize;
    let x_r0 = tid / 16usize;
    let w_r = tid / 4usize;
    let w_k = tid % 4usize;
    let blk_sub = w_k / 2usize;
    let half = w_k % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let row_off = gr * bpr * 2usize;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let w_sh_off = w_r * 64usize + w_k * 16usize;

    let x_base = if two_m {
        (p / 2usize) * 16usize * 64usize
    } else {
        (p / 2usize) * 8usize * 64usize
    };
    let w_base = (p % 2usize) * 32usize * 64usize;

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_vec_base = blk_base * 8usize + x_kv;
        #[unroll]
        for pass in 0..4usize {
            let m = pass * 16usize + x_r0;
            let gb = b_base + m;
            let xv = if gb < batch_u {
                x_rot[gb * vec4_cols + x_vec_base]
            } else {
                Vector::new(0.0f32)
            };
            let sh_off = m * 64usize + x_kv * 4usize;
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_off + c] = f16::cast_from(xv.extract(c));
            }
        }
        dequant_uprog24_half_magic(
            plane_hi,
            plane_lo,
            scales,
            &mut sh_w,
            row_valid,
            row_off,
            rq,
            sc_sh,
            bpr,
            blk_base + blk_sub,
            half,
            w_sh_off,
        );
        sync_cube();
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a0, sh_x.slice(x_base + k_off, SH64), 64u32);
            if two_m {
                cmma::load(
                    &mut a1,
                    sh_x.slice(x_base + 8usize * 64usize + k_off, SH64),
                    64u32,
                );
            }
            cmma::load(&mut b0, sh_w.slice(w_base + k_off, SH64), 64u32);
            cmma::load(
                &mut b1,
                sh_w.slice(w_base + 16usize * 64usize + k_off, SH64),
                64u32,
            );
            cmma::execute(&a0, &b0, &c0, &c0);
            cmma::execute(&a0, &b1, &c1, &c1);
            if two_m {
                cmma::execute(&a1, &b0, &c2, &c2);
                cmma::execute(&a1, &b1, &c3, &c3);
            }
        }
        sync_cube();
        blk_base += 2usize;
    }

    let m0 = if two_m {
        b_base + (p / 2usize) * 16usize
    } else {
        b_base + (p / 2usize) * 8usize
    };
    let n0 = r_base + (p % 2usize) * 32usize;
    if two_m {
        let slot = p * 128usize;
        store_uprog24_xmx_8x16_slot(
            &mut sh_out,
            out,
            &c0,
            slot,
            lane,
            plane_dim,
            m0,
            n0,
            batch_u,
            rows_u,
        );
        store_uprog24_xmx_8x16_slot(
            &mut sh_out,
            out,
            &c1,
            slot,
            lane,
            plane_dim,
            m0,
            n0 + 16usize,
            batch_u,
            rows_u,
        );
        store_uprog24_xmx_8x16_slot(
            &mut sh_out,
            out,
            &c2,
            slot,
            lane,
            plane_dim,
            m0 + 8usize,
            n0,
            batch_u,
            rows_u,
        );
        store_uprog24_xmx_8x16_slot(
            &mut sh_out,
            out,
            &c3,
            slot,
            lane,
            plane_dim,
            m0 + 8usize,
            n0 + 16usize,
            batch_u,
            rows_u,
        );
    } else {
        if p < 8usize {
            let slot = p * 128usize;
            store_uprog24_xmx_8x16_slot(
                &mut sh_out,
                out,
                &c0,
                slot,
                lane,
                plane_dim,
                m0,
                n0,
                batch_u,
                rows_u,
            );
            store_uprog24_xmx_8x16_slot(
                &mut sh_out,
                out,
                &c1,
                slot,
                lane,
                plane_dim,
                m0,
                n0 + 16usize,
                batch_u,
                rows_u,
            );
        }
        sync_cube();
        if p >= 8usize {
            let slot = (p - 8usize) * 128usize;
            store_uprog24_xmx_8x16_slot(
                &mut sh_out,
                out,
                &c0,
                slot,
                lane,
                plane_dim,
                m0,
                n0,
                batch_u,
                rows_u,
            );
            store_uprog24_xmx_8x16_slot(
                &mut sh_out,
                out,
                &c1,
                slot,
                lane,
                plane_dim,
                m0,
                n0 + 16usize,
                batch_u,
                rows_u,
            );
        }
    }
}
