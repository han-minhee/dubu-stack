#[allow(unused_imports)]
use super::bf16::*;
#[allow(unused_imports)]
use super::formats_gemv::*;
#[allow(unused_imports)]
use super::fwht::*;
#[allow(unused_imports)]
use super::kv_q4h::*;
#[allow(unused_imports)]
use super::uma_gemm::*;
#[allow(unused_imports)]
use super::uprog24_gemv::*;

use crate::backend::{GpuBuffer, UmaDevice};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

#[allow(unused_imports)]
use super::*;

/// Shared-memory `64×64` `dp4a` prefill GEMM for `U_PROG24` (`4.25 bpw`) consuming pre-FWHT `Q8_1` input.
/// Eliminates FP32 weight dequantization on non-WMMA `dp4a` iGPUs (e.g. Intel Xe3 `wgpu-vulkan`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn gemm_uprog24_full_q8_1_dp4a_64x64_kernel(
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

/// Hardware WMMA (`16x16x16` `f16 -> f32`) **U_PROG24 (4.25 bpw)** GEMM kernel.
/// `4` waves/WG (`CubeDim = 128`) tile `64` tokens x `64` output rows across `K` in `32`-element blocks.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn gemm_uprog24_full_wmma_tile16_kernel(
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
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let t_base = (swz / n_tiles) * 64usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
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

    let t_in_pass = tid / 8usize;
    let k_v = tid % 8usize;

    let r_loc = tid / 2usize;
    let half = tid % 2usize;
    let gr = r_base + r_loc;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let r_in_q = gr & 3usize;
    let sc_sh = (r_in_q * 8usize) as u32;
    let row_off = if row_valid { gr * bpr * 2usize } else { 0usize };
    let w_sh_off = r_loc * 40usize + half * 16usize;

    for blk in 0..bpr {
        #[unroll]
        for pass in 0..4usize {
            let t_loc = pass * 16usize + t_in_pass;
            let gt = t_base + t_loc;
            let tx_off = t_loc * 40usize + k_v * 4usize;
            if gt < batch_u {
                let xv = x_rot[gt * vec4_cols + blk * 8usize + k_v];
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = z;
                }
            }
        }

        if row_valid {
            let s = unpack_ue5m3(scales[rq * bpr + blk] >> sc_sh);
            let off = row_off + blk * 2usize + half;
            let mut h = plane_hi[off];
            let mut l = plane_lo[off];
            #[unroll]
            for i in 0..16usize {
                let q = ((h & 3u32) << 2u32) | (l & 3u32);
                sh_w[w_sh_off + i] = f16::cast_from(s * (f32::cast_from(q) - 7.5f32));
                h >>= 2u32;
                l >>= 2u32;
            }
        } else {
            let z = f16::new(0.0f32);
            #[unroll]
            for i in 0..16usize {
                sh_w[w_sh_off + i] = z;
            }
        }
        sync_cube();

        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice((wm * 32usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice((wm * 32usize + 16usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 32usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c00, &c00);
            cmma::execute(&a1, &b_mat, &c10, &c10);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 32usize + 16usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c01, &c01);
            cmma::execute(&a1, &b_mat, &c11, &c11);
        }
        sync_cube();
    }

    let sh_base = p * 256usize;
    let wt0 = t_base + wm * 32usize;
    let wt1 = wt0 + 16usize;
    let wr0 = r_base + wn * 32usize;
    let wr1 = wr0 + 16usize;

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c00,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt0 + (idx / 16usize);
        let orow = wr0 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
    sync_plane();

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c01,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt0 + (idx / 16usize);
        let orow = wr1 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
    sync_plane();

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c10,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt1 + (idx / 16usize);
        let orow = wr0 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
    sync_plane();

    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c11,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt1 + (idx / 16usize);
        let orow = wr1 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn dequant_uprog24_half_magic(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    sh_w: &mut Shared<[f16]>,
    row_valid: bool,
    row_off: usize,
    rq: usize,
    sc_sh: u32,
    bpr: usize,
    blk_idx: usize,
    half: usize,
    w_sh_off: usize,
) {
    if row_valid {
        let s = unpack_ue5m3(scales[rq * bpr + blk_idx] >> sc_sh);
        let bias = -7.5f32 * s;
        let off = row_off + blk_idx * 2usize + half;
        let hi = plane_hi[off];
        let lo = plane_lo[off];
        #[unroll]
        for i in 0..16usize {
            let sh = (i * 2usize) as u32;
            let q = (((hi >> sh) & 3u32) << 2u32) | ((lo >> sh) & 3u32);
            sh_w[w_sh_off + i] = f16::cast_from(fma(u32_to_f32_magic(q), s, bias));
        }
    } else {
        let z = f16::new(0.0f32);
        #[unroll]
        for i in 0..16usize {
            sh_w[w_sh_off + i] = z;
        }
    }
}

/// 16-wave/CU (`21,568 B` LDS -> 2 WGs/CU, `CubeDim=256`) coalesced `K_tile = 64` WMMA (`64 x 64`)
/// prefill GEMM for `U_PROG24`: 1-pass `plane_hi`/`plane_lo` load + packed `Vector<f16, 2>` LUT dequant.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn gemm_uprog24_full_wmma_tile64_k64_kernel(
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
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let t_base = (swz / n_tiles) * 64usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    // 21,504 B total LDS (<= 32 KB -> 2 WGs/CU = 16 waves/CU on RDNA 3.5).
    let mut sh_x = Shared::<[f16]>::new_slice(64usize * 68usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 68usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

    let wm = p / 4usize;
    let wn = p % 4usize;
    let c0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c1 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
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

    // 16 threads/row x 16 rows/pass x 4 passes -> coalesced vec4 loads for X[64 x 64].
    let t_in_pass = tid / 16usize;
    let k_v = tid % 16usize;

    // 4 threads/row x 64 rows in 1 single pass -> contiguous plane_hi/plane_lo loads for W[64 x 64].
    let r_loc = tid / 4usize;
    let w_k = tid % 4usize;
    let blk_sub = w_k / 2usize;
    let half = w_k % 2usize;
    let gr = r_base + r_loc;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let row_off = if row_valid { gr * bpr * 2usize } else { 0usize };
    let w_sh_off = r_loc * 68usize + w_k * 16usize;

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_vec_base = blk_base * 8usize + k_v;
        #[unroll]
        for pass in 0..4usize {
            let t_loc = pass * 16usize + t_in_pass;
            let gt = t_base + t_loc;
            let tx_off = t_loc * 68usize + k_v * 4usize;
            if gt < batch_u {
                let xv = x_rot[gt * vec4_cols + x_vec_base];
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = z;
                }
            }
        }

        let blk_idx = blk_base + blk_sub;
        dequant_uprog24_half_magic(
            plane_hi, plane_lo, scales, &mut sh_w, row_valid, row_off, rq, sc_sh, bpr, blk_idx,
            half, w_sh_off,
        );
        sync_cube();

        let x_m0_base = (wm * 32usize) * 68usize;
        let x_m1_base = (wm * 32usize + 16usize) * 68usize;
        let w_n_base = (wn * 16usize) * 68usize;
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, 64usize * 68usize),
                68u32,
            );
            cmma::load(
                &mut a_mat,
                sh_x.slice(x_m0_base + k_off, 64usize * 68usize),
                68u32,
            );
            cmma::execute(&a_mat, &b_mat, &c0, &c0);
            cmma::load(
                &mut a_mat,
                sh_x.slice(x_m1_base + k_off, 64usize * 68usize),
                68u32,
            );
            cmma::execute(&a_mat, &b_mat, &c1, &c1);
        }
        sync_cube();

        blk_base += 2usize;
    }

    let sh_base = wn * 256usize;
    let wt0 = t_base + wm * 32usize;
    let wt1 = wt0 + 16usize;
    let wr0 = r_base + wn * 16usize;

    if wm == 0usize {
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c0,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt0 + (idx / 16usize);
            let orow = wr0 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
        sync_plane();

        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c1,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt1 + (idx / 16usize);
            let orow = wr0 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
    }
    sync_cube();

    if wm == 1usize {
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c0,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt0 + (idx / 16usize);
            let orow = wr0 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
        sync_plane();

        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c1,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt1 + (idx / 16usize);
            let orow = wr0 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
    }
}

/// 16-wave/CU (`30,272 B` LDS -> 2 WGs/CU, `CubeDim=256`) `64 x 128 x 64` WMMA
/// prefill GEMM for `U_PROG24`: doubles WMMA FLOPs per `sh_x` load vs `64x64x64`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn gemm_uprog24_full_wmma_64x128_k64_kernel(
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
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let t_base = (swz / n_tiles) * 64usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(64usize * 68usize);
    let mut sh_w = Shared::<[f16]>::new_slice(128usize * 68usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

    let wm = p / 4usize;
    let wn = p % 4usize;
    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let t_in_pass = tid / 16usize;
    let k_v = tid % 16usize;
    let r_loc0 = tid / 4usize;
    let r_loc1 = r_loc0 + 64usize;
    let w_k = tid % 4usize;
    let blk_sub = w_k / 2usize;
    let half = w_k % 2usize;

    let gr0 = r_base + r_loc0;
    let v0 = gr0 < rows_u;
    let rq0 = gr0 / 4usize;
    let sc_sh0 = ((gr0 & 3usize) * 8usize) as u32;
    let roff0 = if v0 { gr0 * bpr * 2usize } else { 0usize };
    let w_sh0 = r_loc0 * 68usize + w_k * 16usize;

    let gr1 = r_base + r_loc1;
    let v1 = gr1 < rows_u;
    let rq1 = gr1 / 4usize;
    let sc_sh1 = ((gr1 & 3usize) * 8usize) as u32;
    let roff1 = if v1 { gr1 * bpr * 2usize } else { 0usize };
    let w_sh1 = r_loc1 * 68usize + w_k * 16usize;

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_vec_base = blk_base * 8usize + k_v;
        #[unroll]
        for pass in 0..4usize {
            let t_loc = pass * 16usize + t_in_pass;
            let gt = t_base + t_loc;
            let tx_off = t_loc * 68usize + k_v * 4usize;
            if gt < batch_u {
                let xv = x_rot[gt * vec4_cols + x_vec_base];
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = z;
                }
            }
        }

        let blk_idx = blk_base + blk_sub;
        dequant_uprog24_half_magic(
            plane_hi, plane_lo, scales, &mut sh_w, v0, roff0, rq0, sc_sh0, bpr, blk_idx, half,
            w_sh0,
        );
        dequant_uprog24_half_magic(
            plane_hi, plane_lo, scales, &mut sh_w, v1, roff1, rq1, sc_sh1, bpr, blk_idx, half,
            w_sh1,
        );
        sync_cube();

        let x_m0 = (wm * 32usize) * 68usize;
        let x_m1 = (wm * 32usize + 16usize) * 68usize;
        let w_n0 = (wn * 32usize) * 68usize;
        let w_n1 = (wn * 32usize + 16usize) * 68usize;
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a0, sh_x.slice(x_m0 + k_off, 64usize * 68usize), 68u32);
            cmma::load(&mut a1, sh_x.slice(x_m1 + k_off, 64usize * 68usize), 68u32);
            cmma::load(&mut b0, sh_w.slice(w_n0 + k_off, 128usize * 68usize), 68u32);
            cmma::load(&mut b1, sh_w.slice(w_n1 + k_off, 128usize * 68usize), 68u32);
            cmma::execute(&a0, &b0, &c00, &c00);
            cmma::execute(&a0, &b1, &c01, &c01);
            cmma::execute(&a1, &b0, &c10, &c10);
            cmma::execute(&a1, &b1, &c11, &c11);
        }
        sync_cube();

        blk_base += 2usize;
    }

    let sh_base = wn * 256usize;
    let wt0 = t_base + wm * 32usize;
    let wt1 = wt0 + 16usize;
    let wr0 = r_base + wn * 32usize;
    let wr1 = wr0 + 16usize;

    if wm == 0usize {
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c00,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt0 + (idx / 16usize);
            let orow = wr0 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
        sync_plane();
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c01,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt0 + (idx / 16usize);
            let orow = wr1 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
        sync_plane();
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c10,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt1 + (idx / 16usize);
            let orow = wr0 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
        sync_plane();
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c11,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt1 + (idx / 16usize);
            let orow = wr1 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
    }
    sync_cube();
    if wm == 1usize {
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c00,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt0 + (idx / 16usize);
            let orow = wr0 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
        sync_plane();
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c01,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt0 + (idx / 16usize);
            let orow = wr1 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
        sync_plane();
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c10,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt1 + (idx / 16usize);
            let orow = wr0 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
        sync_plane();
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            &c11,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = wt1 + (idx / 16usize);
            let orow = wr1 + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[sh_base + idx];
            }
        }
    }
}

/// High-occupancy `32x32x64` WMMA (`12,864 B` LDS -> 4 WGs/CU) for small-row/small-grid `U_PROG24` GEMMs
/// (e.g. `attn_k`/`attn_v` `[256, 6144]`, `pp64` projections).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn gemm_uprog24_full_wmma_tile32_k64_kernel(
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
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 32usize;
    let t_base = (swz / n_tiles) * 32usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(32usize * 68usize);
    let mut sh_w = Shared::<[f16]>::new_slice(32usize * 68usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
    let c_mat = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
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

    let t_in_pass = tid / 16usize;
    let k_v = tid % 16usize;

    let r_loc = tid / 4usize;
    let w_k = tid % 4usize;
    let blk_sub = w_k / 2usize;
    let half = w_k % 2usize;
    let gr = r_base + r_loc;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let row_off = if row_valid { gr * bpr * 2usize } else { 0usize };
    let w_sh_off = r_loc * 68usize + w_k * 16usize;

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_vec_base = blk_base * 8usize + k_v;
        #[unroll]
        for pass in 0..4usize {
            let t_loc = pass * 8usize + t_in_pass;
            let gt = t_base + t_loc;
            let tx_off = t_loc * 68usize + k_v * 4usize;
            if gt < batch_u {
                let xv = x_rot[gt * vec4_cols + x_vec_base];
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = z;
                }
            }
        }

        let blk_idx = blk_base + blk_sub;
        dequant_uprog24_half_magic(
            plane_hi, plane_lo, scales, &mut sh_w, row_valid, row_off, rq, sc_sh, bpr, blk_idx,
            half, w_sh_off,
        );
        sync_cube();

        let x_m_base = (wm * 16usize) * 68usize;
        let w_n_base = (wn * 16usize) * 68usize;
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a_mat,
                sh_x.slice(x_m_base + k_off, 32usize * 68usize),
                68u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, 32usize * 68usize),
                68u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
        }
        sync_cube();

        blk_base += 2usize;
    }

    let sh_base = p * 256usize;
    let wt0 = t_base + wm * 16usize;
    let wr0 = r_base + wn * 16usize;
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        &c_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let ot = wt0 + (idx / 16usize);
        let orow = wr0 + (idx % 16usize);
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = sh_out[sh_base + idx];
        }
    }
}

/// Shared-memory tiled `f32` **U_PROG24 (4.25 bpw)** GEMM (`BM=64` tokens x `BN=64` rows x `BK=32`).
#[cube]
pub(crate) fn pack_f32_v4(a: f32, b: f32, c: f32, d: f32) -> Vector<f32, Const<4>> {
    let mut v = Vector::<f32, Const<4>>::empty();
    v.insert(0usize, a);
    v.insert(1usize, b);
    v.insert(2usize, c);
    v.insert(3usize, d);
    v
}

#[cube]
pub(super) fn u4_to_f32_unsigned_magic(q: u32) -> f32 {
    f32::reinterpret(0x4B00_0000u32 | (q & 0x0Fu32)) - 8388608.0f32
}

#[cube]
pub(super) fn store_uprog_col4(
    out: &mut [f32],
    gb: usize,
    g_m0: usize,
    batch_u: usize,
    rows_u: usize,
    cv: Vector<f32, Const<4>>,
) {
    if gb < batch_u {
        let row_off = gb * rows_u + g_m0;
        #[unroll]
        for cr in 0..4usize {
            if g_m0 + cr < rows_u {
                out[row_off + cr] = cv.extract(cr);
            }
        }
    }
}

/// High-throughput `64x64x32` `vec4`-shared F32 register-tiled UPROG24 prefill GEMM (`4x8` tile, `CubeDim = 128`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn gemm_uprog24_full_tiled_f32_kernel(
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

/// Wave32 `64x64x32` Apple CMMA `8x8x8` kernel for `U_PROG24` weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_uprog24_full_cmma8_64x64_metal_kernel(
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
    let swz = crate::gemm::swizzle_tile_packed();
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

    let w_r = tid / 4usize;
    let w_kc = tid % 4usize;
    let half = w_kc / 2usize;
    let sub_sh = ((w_kc % 2usize) * 16usize) as u32;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let sh_w_off = w_r * 40usize + w_kc * 8usize;

    for blk in 0..bpr {
        crate::gemm::cmma8_load_x_64x32(
            x_rot, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32,
        );
        if row_valid {
            let s = unpack_ue5m3(scales[rq * bpr + blk] >> sc_sh);
            let bp = gr * bpr * 2usize + blk * 2usize + half;
            let hv = plane_hi[bp];
            let lv = plane_lo[bp];
            #[unroll]
            for i in 0..8usize {
                let sh = sub_sh + (i * 2usize) as u32;
                let q = (((hv >> sh) & 3u32) << 2u32) | ((lv >> sh) & 3u32);
                sh_w[sh_w_off + i] = f16::cast_from((f32::cast_from(q) - 7.5f32) * s);
            }
        } else {
            let z = f16::new(0.0f32);
            #[unroll]
            for i in 0..8usize {
                sh_w[sh_w_off + i] = z;
            }
        }
        sync_cube();
        crate::gemm::cmma8_64x64_step_bk32(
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
    crate::gemm::store_cmma8_64x64_tiles(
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

#[allow(clippy::too_many_arguments)]
pub fn gemm_uprog24_full_q8_1_dp4a(
    dev: &UmaDevice,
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

/// Zero-bank-conflict `128x128x32` (`stride=36`, `26,624 B` LDS -> 2 WGs/CU, `1.333` exec/load)
/// WMMA prefill GEMM for `U_PROG24`: ALL 256 threads active during weight dequant.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn gemm_uprog24_full_wmma_128x128_k32_kernel(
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
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let t_base = (swz / n_tiles) * 128usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c02 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c03 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c12 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c13 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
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

    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    let r_loc = tid / 2usize;
    let half = tid % 2usize;
    let gr = r_base + r_loc;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let row_off = if row_valid { gr * bpr * 2usize } else { 0usize };
    let w_sh_off = r_loc * 36usize + half * 16usize;

    for blk in 0..bpr {
        #[unroll]
        for pass in 0..4usize {
            let m = pass * 32usize + x_r0;
            let gt = t_base + m;
            let tx_off = m * 36usize + x_kv * 4usize;
            if gt < batch_u {
                let xv = x_rot[gt * vec4_cols + blk * 8usize + x_kv];
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = z;
                }
            }
        }

        dequant_uprog24_half_magic(
            plane_hi, plane_lo, scales, &mut sh_w, row_valid, row_off, rq, sc_sh, bpr, blk, half,
            w_sh_off,
        );
        sync_cube();

        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice((wm * 32usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice((wm * 32usize + 16usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c00, &c00);
            cmma::execute(&a1, &b_mat, &c10, &c10);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 16usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c01, &c01);
            cmma::execute(&a1, &b_mat, &c11, &c11);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 32usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c02, &c02);
            cmma::execute(&a1, &b_mat, &c12, &c12);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 48usize) * 36usize + k_off, 4608usize),
                36u32,
            );
            cmma::execute(&a0, &b_mat, &c03, &c03);
            cmma::execute(&a1, &b_mat, &c13, &c13);
        }
        sync_cube();
    }

    let b_warp = t_base + wm * 32usize;
    let r_warp = r_base + wn * 64usize;
    crate::gemm::store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c00,
        p,
        lane,
        b_warp,
        r_warp,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    crate::gemm::store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c01,
        p,
        lane,
        b_warp,
        r_warp + 16usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    crate::gemm::store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c02,
        p,
        lane,
        b_warp,
        r_warp + 32usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    crate::gemm::store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c03,
        p,
        lane,
        b_warp,
        r_warp + 48usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    crate::gemm::store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c10,
        p,
        lane,
        b_warp + 16usize,
        r_warp,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    crate::gemm::store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c11,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 16usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    crate::gemm::store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c12,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 32usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    crate::gemm::store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c13,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 48usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_uprog24_full(
    dev: &UmaDevice,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    if batch == 0 || rows == 0 {
        return;
    }
    if batch == 1
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
        && plane_hi.len.is_multiple_of(2)
        && plane_lo.len.is_multiple_of(2)
    {
        let row_quads = rows.div_ceil(4);
        let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
        unsafe {
            gemv_uprog24_full_row4_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                plane_hi.as_vec2_arg(),
                plane_lo.as_vec2_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 192
        && rows >= 128
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
    {
        let wgs_128 = rows.div_ceil(128) * batch.div_ceil(128);
        if wgs_128 >= 24 {
            let grid_x = rows.div_ceil(128) as u32;
            let grid_y = batch.div_ceil(128) as u32;
            unsafe {
                gemm_uprog24_full_wmma_128x128_k32_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(grid_x, grid_y, 1),
                    CubeDim::new_1d(256),
                    plane_hi.as_arg(),
                    plane_lo.as_arg(),
                    scales.as_arg(),
                    x_rot.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    batch as u32,
                );
            }
            dev.record_launch();
            return;
        }
    }
    if batch >= 16
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && cols.is_multiple_of(64)
        && x_rot.len.is_multiple_of(4)
    {
        if rows >= 128 && batch >= 64 {
            let wgs_64x128 = rows.div_ceil(128) * batch.div_ceil(64);
            if wgs_64x128 >= 40 {
                let grid_x = rows.div_ceil(128) as u32;
                let grid_y = batch.div_ceil(64) as u32;
                unsafe {
                    gemm_uprog24_full_wmma_64x128_k64_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static(grid_x, grid_y, 1),
                        CubeDim::new_1d(256),
                        plane_hi.as_arg(),
                        plane_lo.as_arg(),
                        scales.as_arg(),
                        x_rot.as_vec4_arg(),
                        out.as_arg(),
                        rows as u32,
                        cols as u32,
                        batch as u32,
                    );
                }
                dev.record_launch();
                return;
            }
        }
        let wgs_64 = rows.div_ceil(64) * batch.div_ceil(64);
        if wgs_64 < 64 {
            let grid_x = rows.div_ceil(32) as u32;
            let grid_y = batch.div_ceil(32) as u32;
            unsafe {
                gemm_uprog24_full_wmma_tile32_k64_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(grid_x, grid_y, 1),
                    CubeDim::new_1d(128),
                    plane_hi.as_arg(),
                    plane_lo.as_arg(),
                    scales.as_arg(),
                    x_rot.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    batch as u32,
                );
            }
            dev.record_launch();
            return;
        }
        let grid_x = rows.div_ceil(64) as u32;
        let grid_y = batch.div_ceil(64) as u32;
        unsafe {
            gemm_uprog24_full_wmma_tile64_k64_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(256),
                plane_hi.as_arg(),
                plane_lo.as_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 16
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
    {
        let grid_x = rows.div_ceil(64) as u32;
        let grid_y = batch.div_ceil(64) as u32;
        unsafe {
            gemm_uprog24_full_wmma_tile16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(128),
                plane_hi.as_arg(),
                plane_lo.as_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 16
        && !dev.supports_cmma_f16_f32
        && dev.supports_cmma8_f16_f32
        && dev.profile.plane_dim == 32
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
    {
        let grid_x = rows.div_ceil(64) as u32;
        let grid_y = batch.div_ceil(64) as u32;
        unsafe {
            gemm_uprog24_full_cmma8_64x64_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(256),
                plane_hi.as_arg(),
                plane_lo.as_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 16
        && rows >= 32
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
        && dev.max_units_per_cube >= 128
    {
        let grid_x = rows.div_ceil(64) as u32;
        let grid_y = batch.div_ceil(64) as u32;
        unsafe {
            gemm_uprog24_full_tiled_f32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(128),
                plane_hi.as_arg(),
                plane_lo.as_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if batch <= 8 {
        gemv_uprog24_batched_b2_8(
            dev, plane_hi, plane_lo, scales, x_rot, out, rows, cols, batch,
        );
        return;
    }
    let row_pairs = rows.div_ceil(2);
    let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_pairs);
    let cubes_z = batch.div_ceil(4) as u32;
    unsafe {
        gemm_uprog24_full_tile4_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, cubes_z),
            CubeDim::new_1d(cube_dim),
            plane_hi.as_arg(),
            plane_lo.as_arg(),
            scales.as_arg(),
            x_rot.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

/// Fused `64x64x64` (`30,208 B` LDS -> 2 WGs/CU) WMMA `gate + up + SwiGLU (+ optional FWHT)`
/// prefill kernel for `U_PROG24`: loads `sh_x` once per K-step and eliminates `fused_swiglu`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn gemm_uprog24_gate_up_swiglu_wmma_w32_kernel(
    g_hi: &[u32],
    g_lo: &[u32],
    g_sc: &[u32],
    u_hi: &[u32],
    u_lo: &[u32],
    u_sc: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fuse_fwht: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let t_base = (swz / n_tiles) * 64usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(64usize * 68usize);
    let mut sh_w = Shared::<[f16]>::new_slice(128usize * 68usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

    let wm = p / 4usize;
    let wn = p % 4usize;
    let g0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g1 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u1 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_g = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b_u = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let t_in_pass = tid / 16usize;
    let k_v = tid % 16usize;
    let r_loc = tid / 4usize;
    let w_k = tid % 4usize;
    let blk_sub = w_k / 2usize;
    let half = w_k % 2usize;
    let gr = r_base + r_loc;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let row_off = if row_valid { gr * bpr * 2usize } else { 0usize };
    let w_sh_g = r_loc * 68usize + w_k * 16usize;
    let w_sh_u = (64usize + r_loc) * 68usize + w_k * 16usize;

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_vec_base = blk_base * 8usize + k_v;
        #[unroll]
        for pass in 0..4usize {
            let t_loc = pass * 16usize + t_in_pass;
            let gt = t_base + t_loc;
            let tx_off = t_loc * 68usize + k_v * 4usize;
            if gt < batch_u {
                let xv = x_rot[gt * vec4_cols + x_vec_base];
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = z;
                }
            }
        }

        let blk_idx = blk_base + blk_sub;
        dequant_uprog24_half_magic(
            g_hi, g_lo, g_sc, &mut sh_w, row_valid, row_off, rq, sc_sh, bpr, blk_idx, half, w_sh_g,
        );
        dequant_uprog24_half_magic(
            u_hi, u_lo, u_sc, &mut sh_w, row_valid, row_off, rq, sc_sh, bpr, blk_idx, half, w_sh_u,
        );
        sync_cube();

        let x_m0 = (wm * 32usize) * 68usize;
        let x_m1 = (wm * 32usize + 16usize) * 68usize;
        let w_g = (wn * 16usize) * 68usize;
        let w_u = (64usize + wn * 16usize) * 68usize;
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a0, sh_x.slice(x_m0 + k_off, 64usize * 68usize), 68u32);
            cmma::load(&mut a1, sh_x.slice(x_m1 + k_off, 64usize * 68usize), 68u32);
            cmma::load(&mut b_g, sh_w.slice(w_g + k_off, 128usize * 68usize), 68u32);
            cmma::load(&mut b_u, sh_w.slice(w_u + k_off, 128usize * 68usize), 68u32);
            cmma::execute(&a0, &b_g, &g0, &g0);
            cmma::execute(&a1, &b_g, &g1, &g1);
            cmma::execute(&a0, &b_u, &u0, &u0);
            cmma::execute(&a1, &b_u, &u1, &u1);
        }
        sync_cube();
        blk_base += 2usize;
    }

    crate::gemm::store_gate_up_swiglu_16x64(
        &mut sh_out,
        out,
        &g0,
        &u0,
        p,
        wm,
        wn,
        lane,
        0usize,
        t_base,
        r_base,
        batch_u,
        rows_u,
        1.0f32,
        fuse_fwht,
    );
    crate::gemm::store_gate_up_swiglu_16x64(
        &mut sh_out,
        out,
        &g1,
        &u1,
        p,
        wm,
        wn,
        lane,
        0usize,
        t_base + 16usize,
        r_base,
        batch_u,
        rows_u,
        1.0f32,
        fuse_fwht,
    );
    crate::gemm::store_gate_up_swiglu_16x64(
        &mut sh_out,
        out,
        &g0,
        &u0,
        p,
        wm,
        wn,
        lane,
        1usize,
        t_base + 32usize,
        r_base,
        batch_u,
        rows_u,
        1.0f32,
        fuse_fwht,
    );
    crate::gemm::store_gate_up_swiglu_16x64(
        &mut sh_out,
        out,
        &g1,
        &u1,
        p,
        wm,
        wn,
        lane,
        1usize,
        t_base + 48usize,
        r_base,
        batch_u,
        rows_u,
        1.0f32,
        fuse_fwht,
    );
}

/// Zero-bank-conflict `128x64x32` (`stride=36`, `26,624 B` LDS -> 2 WGs/CU, `1.333` exec/load)
/// fused `gate + up + SwiGLU (+ optional FWHT)` WMMA kernel for `U_PROG24`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn gemm_uprog24_gate_up_swiglu_wmma_128x64_w32_kernel(
    g_hi: &[u32],
    g_lo: &[u32],
    g_sc: &[u32],
    u_hi: &[u32],
    u_lo: &[u32],
    u_sc: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fuse_fwht: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let t_base = (swz / n_tiles) * 128usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
    let g00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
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

    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    let r_loc = tid / 2usize;
    let half = tid % 2usize;
    let is_up = r_loc >= 64usize;
    let gr = r_base + (r_loc % 64usize);
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let row_off = if row_valid { gr * bpr * 2usize } else { 0usize };
    let w_sh_off = r_loc * 36usize + half * 16usize;

    for blk in 0..bpr {
        #[unroll]
        for pass in 0..4usize {
            let m = pass * 32usize + x_r0;
            let gt = t_base + m;
            let tx_off = m * 36usize + x_kv * 4usize;
            if gt < batch_u {
                let xv = x_rot[gt * vec4_cols + blk * 8usize + x_kv];
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_x[tx_off + c] = z;
                }
            }
        }

        if is_up {
            dequant_uprog24_half_magic(
                u_hi, u_lo, u_sc, &mut sh_w, row_valid, row_off, rq, sc_sh, bpr, blk, half,
                w_sh_off,
            );
        } else {
            dequant_uprog24_half_magic(
                g_hi, g_lo, g_sc, &mut sh_w, row_valid, row_off, rq, sc_sh, bpr, blk, half,
                w_sh_off,
            );
        }
        sync_cube();

        let x_m0 = (wm * 32usize) * 36usize;
        let x_m1 = (wm * 32usize + 16usize) * 36usize;
        let wg0 = (wn * 32usize) * 36usize;
        let wg1 = (wn * 32usize + 16usize) * 36usize;
        let wu0 = (64usize + wn * 32usize) * 36usize;
        let wu1 = (64usize + wn * 32usize + 16usize) * 36usize;
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a0, sh_x.slice(x_m0 + k_off, 4608usize), 36u32);
            cmma::load(&mut a1, sh_x.slice(x_m1 + k_off, 4608usize), 36u32);
            cmma::load(&mut b_mat, sh_w.slice(wg0 + k_off, 4608usize), 36u32);
            cmma::execute(&a0, &b_mat, &g00, &g00);
            cmma::execute(&a1, &b_mat, &g10, &g10);
            cmma::load(&mut b_mat, sh_w.slice(wg1 + k_off, 4608usize), 36u32);
            cmma::execute(&a0, &b_mat, &g01, &g01);
            cmma::execute(&a1, &b_mat, &g11, &g11);
            cmma::load(&mut b_mat, sh_w.slice(wu0 + k_off, 4608usize), 36u32);
            cmma::execute(&a0, &b_mat, &u00, &u00);
            cmma::execute(&a1, &b_mat, &u10, &u10);
            cmma::load(&mut b_mat, sh_w.slice(wu1 + k_off, 4608usize), 36u32);
            cmma::execute(&a0, &b_mat, &u01, &u01);
            cmma::execute(&a1, &b_mat, &u11, &u11);
        }
        sync_cube();
    }

    if fuse_fwht {
        #[unroll]
        for wm_t in 0..4usize {
            crate::gemm::store_gate_up_swiglu_128x64_fwht_strip(
                &mut sh_out,
                out,
                &g00,
                &u00,
                &g01,
                &u01,
                p,
                wm,
                wn,
                lane,
                wm_t,
                t_base + wm_t * 32usize,
                r_base,
                batch_u,
                rows_u,
                1.0f32,
            );
            crate::gemm::store_gate_up_swiglu_128x64_fwht_strip(
                &mut sh_out,
                out,
                &g10,
                &u10,
                &g11,
                &u11,
                p,
                wm,
                wn,
                lane,
                wm_t,
                t_base + wm_t * 32usize + 16usize,
                r_base,
                batch_u,
                rows_u,
                1.0f32,
            );
        }
    } else {
        let bw = t_base + wm * 32usize;
        let rw = r_base + wn * 32usize;
        crate::gemm::store_gate_up_swiglu_128x64_direct(
            &mut sh_out,
            out,
            &g00,
            &u00,
            p,
            lane,
            bw,
            rw,
            batch_u,
            rows_u,
            1.0f32,
        );
        crate::gemm::store_gate_up_swiglu_128x64_direct(
            &mut sh_out,
            out,
            &g01,
            &u01,
            p,
            lane,
            bw,
            rw + 16usize,
            batch_u,
            rows_u,
            1.0f32,
        );
        crate::gemm::store_gate_up_swiglu_128x64_direct(
            &mut sh_out,
            out,
            &g10,
            &u10,
            p,
            lane,
            bw + 16usize,
            rw,
            batch_u,
            rows_u,
            1.0f32,
        );
        crate::gemm::store_gate_up_swiglu_128x64_direct(
            &mut sh_out,
            out,
            &g11,
            &u11,
            p,
            lane,
            bw + 16usize,
            rw + 16usize,
            batch_u,
            rows_u,
            1.0f32,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_uprog24_gate_up_swiglu_wmma(
    dev: &UmaDevice,
    g_hi: &GpuBuffer,
    g_lo: &GpuBuffer,
    g_sc: &GpuBuffer,
    u_hi: &GpuBuffer,
    u_lo: &GpuBuffer,
    u_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    fuse_fwht: bool,
) -> bool {
    if batch < 16
        || rows == 0
        || !dev.supports_cmma_f16_f32
        || dev.profile.plane_dim != 32
        || dev.plane_size_min < 32
        || !cols.is_multiple_of(32)
        || !x_rot.len.is_multiple_of(4)
        || (fuse_fwht && !rows.is_multiple_of(64))
    {
        return false;
    }
    let grid_x = rows.div_ceil(64) as u32;
    if batch >= 128 {
        let grid_y = batch.div_ceil(128) as u32;
        unsafe {
            gemm_uprog24_gate_up_swiglu_wmma_128x64_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(256),
                g_hi.as_arg(),
                g_lo.as_arg(),
                g_sc.as_arg(),
                u_hi.as_arg(),
                u_lo.as_arg(),
                u_sc.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
                fuse_fwht,
            );
        }
        dev.record_launch();
        return true;
    }
    if !cols.is_multiple_of(64) {
        return false;
    }
    let grid_y = batch.div_ceil(64) as u32;
    unsafe {
        gemm_uprog24_gate_up_swiglu_wmma_w32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(grid_x, grid_y, 1),
            CubeDim::new_1d(256),
            g_hi.as_arg(),
            g_lo.as_arg(),
            g_sc.as_arg(),
            u_hi.as_arg(),
            u_lo.as_arg(),
            u_sc.as_arg(),
            x_rot.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            batch as u32,
            fuse_fwht,
        );
    }
    dev.record_launch();
    true
}

/// Wave32 FP16 WMMA fused HC Up-Collapse for `U_PROG24`:
/// `lo_rot [batch, hc_lr]` -> `up [4 * h, hc_lr]` (`U_PROG24`) -> sigmoid gate collapse with `xn [batch, 4, h]`
/// -> optional `cur [batch, h]` and/or `cur_fwht [batch, h]` (`FWHT_32` fused via warp shuffles).
/// Grid: `(h / 32, batch.div_ceil(32), 1)`, `CubeDim::new_1d(128)` (`4` Wave32 warps, one stream `s = p` per warp).
/// LDS: `sh_x[32*68] + sh_w[128*68]` f16 + `sh_out[4*256] + sh_cur[16*32]` f32 = `27,904 B <= 32 KiB`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_uprog24_wmma_hc_up_collapse_w32_kernel(
    up_hi: &[u32],
    up_lo: &[u32],
    up_sc: &[u32],
    lo_rot: &[Vector<f32, Const<4>>],
    xn: &[f32],
    cur: &mut [f32],
    cur_fwht: &mut [f32],
    batch: u32,
    h: u32,
    cols: u32,
    #[comptime] write_cur: bool,
    #[comptime] write_cur_fwht: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let d_base = (CUBE_POS_X as usize) * 32usize;
    let b_base = (CUBE_POS_Y as usize) * 32usize;
    let batch_u = batch as usize;
    let h_u = h as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(32usize * 68usize);
    let mut sh_w = Shared::<[f16]>::new_slice(128usize * 68usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);
    let mut sh_cur = Shared::<[f32]>::new_slice(16usize * 32usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    // 4 threads/row x 32 rows = 128 threads -> each thread loads 16 f32s (4 vec4s) for X[32 x 64].
    let xm = tid / 4usize;
    let xk16 = tid % 4usize;
    let gm_x = b_base + xm;
    let x_valid = gm_x < batch_u;
    let x_sh_off = xm * 68usize + xk16 * 16usize;

    // 4 threads/row x 32 rows x 4 stream passes -> all 128 threads active for W[128 x 64].
    let w_r = tid / 4usize;
    let w_k = tid % 4usize;
    let blk_sub = w_k / 2usize;
    let half = w_k % 2usize;
    let w_k16_off = w_k * 16usize;

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let blk_idx = blk_base + blk_sub;
        if x_valid {
            let xv_base = gm_x * vec4_cols + blk_base * 8usize + xk16 * 4usize;
            #[unroll]
            for v_i in 0..4usize {
                let xv = lo_rot[xv_base + v_i];
                #[unroll]
                for c in 0..4usize {
                    sh_x[x_sh_off + v_i * 4usize + c] = f16::cast_from(xv.extract(c));
                }
            }
        } else {
            let z = f16::new(0.0f32);
            #[unroll]
            for c in 0..16usize {
                sh_x[x_sh_off + c] = z;
            }
        }

        #[unroll]
        for pass in 0..4usize {
            let gr = pass * h_u + d_base + w_r;
            let rq = gr / 4usize;
            let sc_sh = ((gr & 3usize) * 8usize) as u32;
            let row_off = gr * bpr * 2usize;
            let w_sh_off = (pass * 32usize + w_r) * 68usize + w_k16_off;
            dequant_uprog24_half_magic(
                up_hi, up_lo, up_sc, &mut sh_w, true, row_off, rq, sc_sh, bpr, blk_idx, half,
                w_sh_off,
            );
        }
        sync_cube();

        let p_w_base = p * 32usize * 68usize;
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a0, sh_x.slice(k_off, 32usize * 68usize), 68u32);
            cmma::load(
                &mut a1,
                sh_x.slice(16usize * 68usize + k_off, 32usize * 68usize),
                68u32,
            );
            cmma::load(
                &mut b0,
                sh_w.slice(p_w_base + k_off, 128usize * 68usize),
                68u32,
            );
            cmma::load(
                &mut b1,
                sh_w.slice(p_w_base + 16usize * 68usize + k_off, 128usize * 68usize),
                68u32,
            );
            cmma::execute(&a0, &b0, &c00, &c00);
            cmma::execute(&a0, &b1, &c01, &c01);
            cmma::execute(&a1, &b0, &c10, &c10);
            cmma::execute(&a1, &b1, &c11, &c11);
        }
        sync_cube();
        blk_base += 2usize;
    }

    let inv_hc = 0.25f32;
    let lane_u32 = lane as u32;
    #[unroll]
    for m_half in 0..2usize {
        let m_off = m_half * 16usize;
        if comptime!(true) {
            if m_half == 0usize {
                cmma::store(
                    sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
                    &c00,
                    16u32,
                    MatrixLayout::RowMajor,
                );
            } else {
                cmma::store(
                    sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
                    &c10,
                    16u32,
                    MatrixLayout::RowMajor,
                );
            }
            sync_cube();
            #[unroll]
            for e in 0..2usize {
                let idx = tid + e * 128usize;
                let t_loc = idx / 16usize;
                let d16 = idx % 16usize;
                let gm = b_base + m_off + t_loc;
                if gm < batch_u {
                    let mut acc = 0.0f32;
                    #[unroll]
                    for s in 0..4usize {
                        let g_v = sh_out[s * 256usize + idx];
                        let sig = 1.0f32 / (1.0f32 + f32::exp(-g_v));
                        acc = fma(xn[(gm * 4usize + s) * h_u + d_base + d16], sig, acc);
                    }
                    sh_cur[t_loc * 32usize + d16] = acc * inv_hc;
                }
            }
            sync_cube();

            if m_half == 0usize {
                cmma::store(
                    sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
                    &c01,
                    16u32,
                    MatrixLayout::RowMajor,
                );
            } else {
                cmma::store(
                    sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
                    &c11,
                    16u32,
                    MatrixLayout::RowMajor,
                );
            }
            sync_cube();
            #[unroll]
            for e in 0..2usize {
                let idx = tid + e * 128usize;
                let t_loc = idx / 16usize;
                let d16 = idx % 16usize;
                let gm = b_base + m_off + t_loc;
                if gm < batch_u {
                    let mut acc = 0.0f32;
                    #[unroll]
                    for s in 0..4usize {
                        let g_v = sh_out[s * 256usize + idx];
                        let sig = 1.0f32 / (1.0f32 + f32::exp(-g_v));
                        acc = fma(
                            xn[(gm * 4usize + s) * h_u + d_base + 16usize + d16],
                            sig,
                            acc,
                        );
                    }
                    sh_cur[t_loc * 32usize + 16usize + d16] = acc * inv_hc;
                }
            }
            sync_cube();

            #[unroll]
            for pass in 0..4usize {
                let t_loc = pass * 4usize + p;
                let gm = b_base + m_off + t_loc;
                if gm < batch_u {
                    let v = sh_cur[t_loc * 32usize + lane];
                    if comptime!(write_cur) {
                        cur[gm * h_u + d_base + lane] = v;
                    }
                    if comptime!(write_cur_fwht) {
                        let rv = shuffle_fwht32_lane(v, lane_u32);
                        cur_fwht[gm * h_u + d_base + lane] = rv;
                    }
                }
            }
            if m_half == 0usize {
                sync_cube();
            }
        }
    }
}

/// Launch Wave32 FP16 WMMA fused HC Up-Collapse for `U_PROG24` (`hc == 4`, `h % 32 == 0`, `cols % 64 == 0`).
#[allow(clippy::too_many_arguments)]
pub fn gemm_uprog24_wmma_hc_up_collapse_w32(
    dev: &UmaDevice,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    lo_rot: &GpuBuffer,
    xn: &GpuBuffer,
    cur_opt: Option<&GpuBuffer>,
    cur_fwht_opt: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    h: usize,
    cols: usize,
) -> bool {
    if batch == 0
        || hc != 4
        || !h.is_multiple_of(32)
        || !cols.is_multiple_of(64)
        || !dev.supports_cmma_f16_f32
        || dev.profile.plane_dim != 32
        || dev.plane_size_min < 32
        || !lo_rot.len.is_multiple_of(4)
        || (cur_opt.is_none() && cur_fwht_opt.is_none())
    {
        return false;
    }
    let write_cur = cur_opt.is_some();
    let write_cur_fwht = cur_fwht_opt.is_some();
    let cur = cur_opt.unwrap_or_else(|| cur_fwht_opt.unwrap());
    let cur_fwht = cur_fwht_opt.unwrap_or_else(|| cur_opt.unwrap());
    let grid_x = (h / 32) as u32;
    let grid_y = batch.div_ceil(32) as u32;
    unsafe {
        gemm_uprog24_wmma_hc_up_collapse_w32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(grid_x, grid_y, 1),
            CubeDim::new_1d(128),
            up_hi.as_arg(),
            up_lo.as_arg(),
            up_sc.as_arg(),
            lo_rot.as_vec4_arg(),
            xn.as_arg(),
            cur.as_arg(),
            cur_fwht.as_arg(),
            batch as u32,
            h as u32,
            cols as u32,
            write_cur,
            write_cur_fwht,
        );
    }
    dev.record_launch();
    true
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_full(
    dev: &UmaDevice,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    if rows.is_multiple_of(4)
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
        && plane_hi.len.is_multiple_of(2)
        && plane_lo.len.is_multiple_of(2)
    {
        let row_quads = rows / 4;
        let (cube_dim, cubes_x, cubes_y) = rq_grid(dev, row_quads);
        unsafe {
            gemv_uprog24_rowquad_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                plane_hi.as_vec2_arg(),
                plane_lo.as_vec2_arg(),
                scales.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
            );
        }
        dev.record_launch();
        return;
    }
    gemm_uprog24_full(dev, plane_hi, plane_lo, scales, x_rot, out, 1, rows, cols);
}
