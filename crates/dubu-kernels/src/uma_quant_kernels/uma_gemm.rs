#[allow(unused_imports)]
use super::bf16::*;
#[allow(unused_imports)]
use super::formats_gemv::*;
#[allow(unused_imports)]
use super::fwht::*;
#[allow(unused_imports)]
use super::kv_q4h::*;
#[allow(unused_imports)]
use super::uprog24_gemm::*;
#[allow(unused_imports)]
use super::uprog24_gemv::*;

use crate::backend::{GpuBuffer, UmaDevice};
use crate::gemm::{load_x_tile_64x32_f32_vec4, store_tile_64x64};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

#[allow(unused_imports)]
use super::*;

// ============================================================================
// 8. Register-to-Tile Prefill GEMM (`16x16x16` WMMA + Portable F32 Tiled)
// ============================================================================

/// Uniform lane extraction helper for Row-Quad `Vector<u32, Const<4>>`.
#[cube]
pub(crate) fn vec4_extract(v: Vector<u32, Const<4>>, lane: usize) -> u32 {
    if lane == 0usize {
        v.extract(0usize)
    } else if lane == 1usize {
        v.extract(1usize)
    } else if lane == 2usize {
        v.extract(2usize)
    } else {
        v.extract(3usize)
    }
}

/// Generic UMA format selector for unified register-to-tile prefill GEMM (`B >= 32`).
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn load_uma_block32_row(
    plane_a: &[Vector<u32, Const<4>>],
    plane_b: &[Vector<u32, Const<4>>],
    scales_a: &[u32],
    scales_b: &[u32],
    rq: usize,
    r_in_q: usize,
    blk: usize,
    bpr: usize,
    #[comptime] fmt_id: u32,
) -> Array<f32> {
    let mut dst = Array::<f32>::new(32usize);
    let sc_bpr = if comptime!(fmt_id == 6u32) {
        bpr / 2usize
    } else {
        bpr
    };
    let sc_idx = if comptime!(fmt_id == 6u32) {
        blk / 2usize
    } else {
        blk
    };
    let sp = scales_a[rq * sc_bpr + sc_idx];
    let s = unpack_ue5m3(sp >> ((r_in_q * 8usize) as u32));
    if comptime!(fmt_id == 0u32 || fmt_id == 6u32) {
        // U2_I8 / U2_I8_64
        for half in 0..2usize {
            let w = vec4_extract(plane_a[(rq * bpr + blk) * 2usize + half], r_in_q);
            for i in 0..16usize {
                let u = (w >> ((i * 2usize) as u32)) & 3u32;
                dst[half * 16usize + i] = (f32::cast_from(u) - 1.5f32) * s;
            }
        }
    } else if comptime!(fmt_id == 1u32) {
        // U3_SLICED
        let m1 = vec4_extract(plane_b[rq * bpr + blk], r_in_q);
        for half in 0..2usize {
            let w2 = vec4_extract(plane_a[(rq * bpr + blk) * 2usize + half], r_in_q);
            for i in 0..16usize {
                let idx = half * 16usize + i;
                let u = (((w2 >> ((i * 2usize) as u32)) & 3u32) << 1u32)
                    | ((m1 >> (idx as u32)) & 1u32);
                dst[idx] = (f32::cast_from(u) - 3.5f32) * s;
            }
        }
    } else if comptime!(fmt_id == 2u32) {
        // U_RES24
        let spr = scales_b[rq * bpr + blk];
        let sr = unpack_ue5m3(spr >> ((r_in_q * 8usize) as u32));
        for half in 0..2usize {
            let wb = vec4_extract(plane_a[(rq * bpr + blk) * 2usize + half], r_in_q);
            let wr = vec4_extract(plane_b[(rq * bpr + blk) * 2usize + half], r_in_q);
            for i in 0..16usize {
                let ub = (wb >> ((i * 2usize) as u32)) & 3u32;
                let ur = (wr >> ((i * 2usize) as u32)) & 3u32;
                dst[half * 16usize + i] =
                    (f32::cast_from(ub) - 1.5f32) * s + (f32::cast_from(ur) - 1.5f32) * sr;
            }
        }
    } else if comptime!(fmt_id == 3u32) {
        // U_PROG45
        let m1 = vec4_extract(plane_b[rq * bpr + blk], r_in_q);
        for chunk in 0..4usize {
            let w4 = vec4_extract(plane_a[(rq * bpr + blk) * 4usize + chunk], r_in_q);
            for j in 0..8usize {
                let idx = chunk * 8usize + j;
                let u = (((w4 >> ((j * 4usize) as u32)) & 15u32) << 1u32)
                    | ((m1 >> (idx as u32)) & 1u32);
                dst[idx] = (f32::cast_from(u) - 15.5f32) * s;
            }
        }
    } else if comptime!(fmt_id == 4u32) {
        // U_PROG46
        let b2_0 = vec4_extract(plane_b[(rq * bpr + blk) * 2usize], r_in_q);
        let b2_1 = vec4_extract(plane_b[(rq * bpr + blk) * 2usize + 1usize], r_in_q);
        for chunk in 0..4usize {
            let w4 = vec4_extract(plane_a[(rq * bpr + blk) * 4usize + chunk], r_in_q);
            let b2_w = if chunk < 2usize { b2_0 } else { b2_1 };
            let c_sub = (chunk % 2usize) * 8usize;
            for j in 0..8usize {
                let idx = chunk * 8usize + j;
                let b4 = (w4 >> ((j * 4usize) as u32)) & 15u32;
                let b2 = (b2_w >> (((c_sub + j) * 2usize) as u32)) & 3u32;
                dst[idx] = (f32::cast_from((b4 << 2u32) | b2) - 31.5f32) * s;
            }
        }
    } else {
        // U8_H
        for chunk in 0..8usize {
            let wq = vec4_extract(plane_a[(rq * bpr + blk) * 8usize + chunk], r_in_q);
            for j in 0..4usize {
                let qi = i8_low_to_i32(wq >> ((j * 8usize) as u32));
                dst[chunk * 4usize + j] = f32::cast_from(qi) * s;
            }
        }
    }
    dst
}

/// Register-to-tile `16x16x16` WMMA (`+8` padded `64x40` LDS tiles, zero SMEM LUTs) prefill GEMM
/// for all canonical `.dubu` UMA Row-Quad formats.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_uma_wmma_tile16_kernel(
    plane_a: &[Vector<u32, Const<4>>],
    plane_b: &[Vector<u32, Const<4>>],
    scales_a: &[u32],
    scales_b: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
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

        load_uma_tile_64x32_f16(
            plane_a, plane_b, scales_a, scales_b, &mut sh_w, blk, r_base, rows_u, bpr, tid, fmt_id,
        );
        load_uma_tile_64x32_f16(
            plane_a,
            plane_b,
            scales_a,
            scales_b,
            &mut sh_w,
            blk,
            r_base,
            rows_u,
            bpr,
            tid + 128usize,
            fmt_id,
        );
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
    sync_plane();
}

/// Split-Wave64 `64`-thread zero-spill Row-Quad `64x32` dequantizer for `128`-thread
/// `64x64x32` tiled `vec4` GEMM. Threads `0..64` (Wave 0) decode `16` Row-Quads x `4` 8-col
/// chunks into `buf_w[k * 16 + mg]`, loading scales/plane_b once per 8 columns while Wave 1
/// (`tid 64..128`) concurrently loads activations into `buf_x`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn load_uma_tile_vec4_64t(
    plane_a: &[Vector<u32, Const<4>>],
    plane_b: &[Vector<u32, Const<4>>],
    scales_a: &[u32],
    scales_b: &[u32],
    buf_w: &mut Shared<[Vector<f32, Const<4>>]>,
    blk: usize,
    r_base: usize,
    rows_u: usize,
    bpr: usize,
    lt: usize,
    #[comptime] fmt_id: u32,
) {
    let mg = lt / 4usize;
    let kc = lt % 4usize;
    let k_base = kc * 8usize;
    let gm0 = r_base + mg * 4usize;
    if gm0 >= rows_u {
        #[unroll]
        for i in 0..8usize {
            buf_w[(k_base + i) * 16usize + mg] = Vector::new(0.0f32);
        }
    } else {
        let rq = gm0 / 4usize;
        let sc_bpr = if comptime!(fmt_id == 6u32) {
            bpr / 2usize
        } else {
            bpr
        };
        let sc_idx = if comptime!(fmt_id == 6u32) {
            blk / 2usize
        } else {
            blk
        };
        let sp = scales_a[rq * sc_bpr + sc_idx];
        let s_vec = pack_f32_v4(
            unpack_ue5m3(sp),
            unpack_ue5m3(sp >> 8u32),
            unpack_ue5m3(sp >> 16u32),
            unpack_ue5m3(sp >> 24u32),
        );
        let half = kc / 2usize;
        let k_sub_in_half = kc % 2usize;
        let sh2_base = k_sub_in_half * 16usize;
        if comptime!(fmt_id == 0u32 || fmt_id == 6u32) {
            // U2_I8 / U2_I8_64
            let wv = plane_a[(rq * bpr + blk) * 2usize + half];
            let w0 = wv.extract(0usize);
            let w1 = wv.extract(1usize);
            let w2 = wv.extract(2usize);
            let w3 = wv.extract(3usize);
            let bias_vec = s_vec * Vector::new(-1.5f32);
            #[unroll]
            for i in 0..8usize {
                let sh = (sh2_base + i * 2usize) as u32;
                let qv = pack_f32_v4(
                    u32_to_f32_magic((w0 >> sh) & 3u32),
                    u32_to_f32_magic((w1 >> sh) & 3u32),
                    u32_to_f32_magic((w2 >> sh) & 3u32),
                    u32_to_f32_magic((w3 >> sh) & 3u32),
                );
                buf_w[(k_base + i) * 16usize + mg] = fma(qv, s_vec, bias_vec);
            }
        } else if comptime!(fmt_id == 1u32) {
            // U3_SLICED
            let w2 = plane_a[(rq * bpr + blk) * 2usize + half];
            let w1 = plane_b[rq * bpr + blk];
            let w20 = w2.extract(0usize);
            let w21 = w2.extract(1usize);
            let w22 = w2.extract(2usize);
            let w23 = w2.extract(3usize);
            let w10 = w1.extract(0usize);
            let w11 = w1.extract(1usize);
            let w12 = w1.extract(2usize);
            let w13 = w1.extract(3usize);
            let bias_vec = s_vec * Vector::new(-3.5f32);
            #[unroll]
            for i in 0..8usize {
                let sh2 = (sh2_base + i * 2usize) as u32;
                let sh1 = (k_base + i) as u32;
                let u0 = (((w20 >> sh2) & 3u32) << 1u32) | ((w10 >> sh1) & 1u32);
                let u1 = (((w21 >> sh2) & 3u32) << 1u32) | ((w11 >> sh1) & 1u32);
                let u2 = (((w22 >> sh2) & 3u32) << 1u32) | ((w12 >> sh1) & 1u32);
                let u3 = (((w23 >> sh2) & 3u32) << 1u32) | ((w13 >> sh1) & 1u32);
                let qv = pack_f32_v4(
                    u32_to_f32_magic(u0),
                    u32_to_f32_magic(u1),
                    u32_to_f32_magic(u2),
                    u32_to_f32_magic(u3),
                );
                buf_w[(k_base + i) * 16usize + mg] = fma(qv, s_vec, bias_vec);
            }
        } else if comptime!(fmt_id == 2u32) {
            // U_RES24
            let spr = scales_b[rq * bpr + blk];
            let sr_vec = pack_f32_v4(
                unpack_ue5m3(spr),
                unpack_ue5m3(spr >> 8u32),
                unpack_ue5m3(spr >> 16u32),
                unpack_ue5m3(spr >> 24u32),
            );
            let bias_b = s_vec * Vector::new(-1.5f32);
            let bias_r = sr_vec * Vector::new(-1.5f32);
            let wb = plane_a[(rq * bpr + blk) * 2usize + half];
            let wr = plane_b[(rq * bpr + blk) * 2usize + half];
            let wb0 = wb.extract(0usize);
            let wb1 = wb.extract(1usize);
            let wb2 = wb.extract(2usize);
            let wb3 = wb.extract(3usize);
            let wr0 = wr.extract(0usize);
            let wr1 = wr.extract(1usize);
            let wr2 = wr.extract(2usize);
            let wr3 = wr.extract(3usize);
            #[unroll]
            for i in 0..8usize {
                let sh = (sh2_base + i * 2usize) as u32;
                let qb = pack_f32_v4(
                    u32_to_f32_magic((wb0 >> sh) & 3u32),
                    u32_to_f32_magic((wb1 >> sh) & 3u32),
                    u32_to_f32_magic((wb2 >> sh) & 3u32),
                    u32_to_f32_magic((wb3 >> sh) & 3u32),
                );
                let qr = pack_f32_v4(
                    u32_to_f32_magic((wr0 >> sh) & 3u32),
                    u32_to_f32_magic((wr1 >> sh) & 3u32),
                    u32_to_f32_magic((wr2 >> sh) & 3u32),
                    u32_to_f32_magic((wr3 >> sh) & 3u32),
                );
                buf_w[(k_base + i) * 16usize + mg] =
                    fma(qb, s_vec, bias_b) + fma(qr, sr_vec, bias_r);
            }
        } else if comptime!(fmt_id == 3u32) {
            // U_PROG45: 1 plane_a vec4 + 1 plane_b vec4 cover all 8 columns `kc`.
            let w4 = plane_a[(rq * bpr + blk) * 4usize + kc];
            let w1 = plane_b[rq * bpr + blk];
            let w40 = w4.extract(0usize);
            let w41 = w4.extract(1usize);
            let w42 = w4.extract(2usize);
            let w43 = w4.extract(3usize);
            let w10 = w1.extract(0usize);
            let w11 = w1.extract(1usize);
            let w12 = w1.extract(2usize);
            let w13 = w1.extract(3usize);
            let bias_vec = s_vec * Vector::new(-15.5f32);
            #[unroll]
            for i in 0..8usize {
                let sh4 = (i * 4usize) as u32;
                let sh1 = (k_base + i) as u32;
                let u0 = (((w40 >> sh4) & 15u32) << 1u32) | ((w10 >> sh1) & 1u32);
                let u1 = (((w41 >> sh4) & 15u32) << 1u32) | ((w11 >> sh1) & 1u32);
                let u2 = (((w42 >> sh4) & 15u32) << 1u32) | ((w12 >> sh1) & 1u32);
                let u3 = (((w43 >> sh4) & 15u32) << 1u32) | ((w13 >> sh1) & 1u32);
                let qv = pack_f32_v4(
                    u32_to_f32_magic(u0),
                    u32_to_f32_magic(u1),
                    u32_to_f32_magic(u2),
                    u32_to_f32_magic(u3),
                );
                buf_w[(k_base + i) * 16usize + mg] = fma(qv, s_vec, bias_vec);
            }
        } else if comptime!(fmt_id == 4u32) {
            // U_PROG46: 1 plane_a vec4 + 1 plane_b vec4 cover all 8 columns `kc`.
            let w4 = plane_a[(rq * bpr + blk) * 4usize + kc];
            let b2 = plane_b[(rq * bpr + blk) * 2usize + half];
            let w40 = w4.extract(0usize);
            let w41 = w4.extract(1usize);
            let w42 = w4.extract(2usize);
            let w43 = w4.extract(3usize);
            let b20 = b2.extract(0usize);
            let b21 = b2.extract(1usize);
            let b22 = b2.extract(2usize);
            let b23 = b2.extract(3usize);
            let bias_vec = s_vec * Vector::new(-31.5f32);
            #[unroll]
            for i in 0..8usize {
                let sh4 = (i * 4usize) as u32;
                let sh2 = (sh2_base + i * 2usize) as u32;
                let u0 = (((w40 >> sh4) & 15u32) << 2u32) | ((b20 >> sh2) & 3u32);
                let u1 = (((w41 >> sh4) & 15u32) << 2u32) | ((b21 >> sh2) & 3u32);
                let u2 = (((w42 >> sh4) & 15u32) << 2u32) | ((b22 >> sh2) & 3u32);
                let u3 = (((w43 >> sh4) & 15u32) << 2u32) | ((b23 >> sh2) & 3u32);
                let qv = pack_f32_v4(
                    u32_to_f32_magic(u0),
                    u32_to_f32_magic(u1),
                    u32_to_f32_magic(u2),
                    u32_to_f32_magic(u3),
                );
                buf_w[(k_base + i) * 16usize + mg] = fma(qv, s_vec, bias_vec);
            }
        } else {
            // U8_H: 2 consecutive K-quads per 8-col chunk `kc`.
            #[unroll]
            for q_sub in 0..2usize {
                let kq = kc * 2usize + q_sub;
                let vq = plane_a[(rq * bpr + blk) * 8usize + kq];
                let w0 = vq.extract(0usize);
                let w1 = vq.extract(1usize);
                let w2 = vq.extract(2usize);
                let w3 = vq.extract(3usize);
                let col_off = k_base + q_sub * 4usize;
                #[unroll]
                for j in 0..4usize {
                    let sh = (j * 8usize) as u32;
                    let qv = pack_f32_v4(
                        f32::cast_from(i8_low_to_i32(w0 >> sh)),
                        f32::cast_from(i8_low_to_i32(w1 >> sh)),
                        f32::cast_from(i8_low_to_i32(w2 >> sh)),
                        f32::cast_from(i8_low_to_i32(w3 >> sh)),
                    );
                    buf_w[(col_off + j) * 16usize + mg] = qv * s_vec;
                }
            }
        }
    }
}

/// Split-Wave64 `64x64x32` `vec4` register-tiled (`16 KiB` SMEM, `4x8` tile)
/// portable prefill GEMM for all `.dubu` UMA Row-Quad formats (`CubeDim = 128`).
/// Wave 0 (`tid 0..64`) dequantizes weights while Wave 1 (`tid 64..128`) loads activations.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_uma_tiled_f32_vec4_kernel(
    plane_a: &[Vector<u32, Const<4>>],
    plane_b: &[Vector<u32, Const<4>>],
    scales_a: &[u32],
    scales_b: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
) {
    let tid = UNIT_POS_X as usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;
    let b_base = (CUBE_POS_Y as usize) * 64usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut buf_w = Shared::<[Vector<f32, Const<4>>]>::new_slice(512usize);
    let mut buf_x = Shared::<[Vector<f32, Const<4>>]>::new_slice(512usize);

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

    for blk in 0..bpr {
        if tid < 64usize {
            load_uma_tile_vec4_64t(
                plane_a, plane_b, scales_a, scales_b, &mut buf_w, blk, r_base, rows_u, bpr, tid,
                fmt_id,
            );
        } else {
            load_x_tile_64x32_f32_vec4(
                x_rot,
                &mut buf_x,
                blk,
                b_base,
                batch_u,
                vec4_cols,
                tid - 64usize,
            );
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
    }

    store_tile_64x64(
        out,
        b_base + th_c * 8usize,
        r_base + th_r * 4usize,
        batch_u,
        rows_u,
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
    );
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_uma_tiled_f32_kernel(
    plane_a: &[Vector<u32, Const<4>>],
    plane_b: &[Vector<u32, Const<4>>],
    scales_a: &[u32],
    scales_b: &[u32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
) {
    let tid = UNIT_POS_X as usize;
    let tx = tid % 32usize; // weight row inside 32-row tile
    let ty = tid / 32usize; // 0..8 (each thread computes 4 batch tokens: ty, ty+8, ty+16, ty+24)
    let r_base = (CUBE_POS_X as usize) * 32usize;
    let t_base = (CUBE_POS_Y as usize) * 32usize;

    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    let bpr = cols_u / 32usize;

    let mut sh_w = Shared::<[f32]>::new_slice(32usize * 33usize);
    let mut sh_x = Shared::<[f32]>::new_slice(32usize * 33usize);

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let gr = r_base + tx;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let r_in_q = gr & 3usize;

    for blk in 0..bpr {
        // Load 32x32 X tile into sh_x[t_loc * 33 + k]
        for pass in 0..4usize {
            let t_loc = ty + pass * 8usize;
            let gt = t_base + t_loc;
            sh_x[t_loc * 33usize + tx] = if gt < batch_u {
                x_rot[gt * cols_u + blk * 32usize + tx]
            } else {
                0.0f32
            };
        }
        // Cooperative load/dequantize 32 weight rows x 32 K into sh_w[r_loc * 33 + k]
        if ty == 0usize {
            if row_valid {
                let vals = load_uma_block32_row(
                    plane_a, plane_b, scales_a, scales_b, rq, r_in_q, blk, bpr, fmt_id,
                );
                for k in 0..32usize {
                    sh_w[tx * 33usize + k] = vals[k];
                }
            } else {
                for k in 0..32usize {
                    sh_w[tx * 33usize + k] = 0.0f32;
                }
            }
        }
        sync_cube();

        for k in 0..32usize {
            let wv = sh_w[tx * 33usize + k];
            acc0 = fma(wv, sh_x[ty * 33usize + k], acc0);
            acc1 = fma(wv, sh_x[(ty + 8usize) * 33usize + k], acc1);
            acc2 = fma(wv, sh_x[(ty + 16usize) * 33usize + k], acc2);
            acc3 = fma(wv, sh_x[(ty + 24usize) * 33usize + k], acc3);
        }
        sync_cube();
    }

    if row_valid {
        let gt0 = t_base + ty;
        let gt1 = t_base + ty + 8usize;
        let gt2 = t_base + ty + 16usize;
        let gt3 = t_base + ty + 24usize;
        if gt0 < batch_u {
            out[gt0 * rows_u + gr] = acc0;
        }
        if gt1 < batch_u {
            out[gt1 * rows_u + gr] = acc1;
        }
        if gt2 < batch_u {
            out[gt2 * rows_u + gr] = acc2;
        }
        if gt3 < batch_u {
            out[gt3 * rows_u + gr] = acc3;
        }
    }
}

/// Cooperative 256-thread zero-spill Row-Quad `64x32` dequantizer into `sh_w[row * 40 + k]` (`f16`).
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn load_uma_tile_64x32_f16(
    plane_a: &[Vector<u32, Const<4>>],
    plane_b: &[Vector<u32, Const<4>>],
    scales_a: &[u32],
    scales_b: &[u32],
    sh_w: &mut Shared<[f16]>,
    blk: usize,
    r_base: usize,
    rows_u: usize,
    bpr: usize,
    tid: usize,
    #[comptime] fmt_id: u32,
) {
    let mg = tid / 16usize;
    let kp = tid % 16usize;
    let k0 = kp * 2usize;
    let k1 = k0 + 1usize;
    let r_loc0 = mg * 4usize;
    let gm0 = r_base + r_loc0;
    if gm0 >= rows_u {
        let z = f16::new(0.0f32);
        #[unroll]
        for r in 0..4usize {
            let off = (r_loc0 + r) * 40usize;
            sh_w[off + k0] = z;
            sh_w[off + k1] = z;
        }
    } else {
        let rq = gm0 / 4usize;
        let sc_bpr = if comptime!(fmt_id == 6u32) {
            bpr / 2usize
        } else {
            bpr
        };
        let sc_idx = if comptime!(fmt_id == 6u32) {
            blk / 2usize
        } else {
            blk
        };
        let sp = scales_a[rq * sc_bpr + sc_idx];
        let s_vec = pack_f32_v4(
            unpack_ue5m3(sp),
            unpack_ue5m3(sp >> 8u32),
            unpack_ue5m3(sp >> 16u32),
            unpack_ue5m3(sp >> 24u32),
        );
        if comptime!(fmt_id == 0u32 || fmt_id == 6u32) {
            let half = k0 / 16usize;
            let wv = plane_a[(rq * bpr + blk) * 2usize + half];
            let sh0 = ((k0 % 16usize) * 2usize) as u32;
            #[unroll]
            for r in 0..4usize {
                let s = s_vec.extract(r);
                let w = vec4_extract(wv, r) >> sh0;
                let off = (r_loc0 + r) * 40usize;
                sh_w[off + k0] = f16::cast_from((u32_to_f32_magic(w & 3u32) - 1.5f32) * s);
                sh_w[off + k1] =
                    f16::cast_from((u32_to_f32_magic((w >> 2u32) & 3u32) - 1.5f32) * s);
            }
        } else if comptime!(fmt_id == 1u32) {
            let half = k0 / 16usize;
            let w2v = plane_a[(rq * bpr + blk) * 2usize + half];
            let w1v = plane_b[rq * bpr + blk];
            let sh2 = ((k0 % 16usize) * 2usize) as u32;
            let sh1 = k0 as u32;
            #[unroll]
            for r in 0..4usize {
                let s = s_vec.extract(r);
                let w2 = vec4_extract(w2v, r) >> sh2;
                let w1 = vec4_extract(w1v, r) >> sh1;
                let u0 = ((w2 & 3u32) << 1u32) | (w1 & 1u32);
                let u1 = (((w2 >> 2u32) & 3u32) << 1u32) | ((w1 >> 1u32) & 1u32);
                let off = (r_loc0 + r) * 40usize;
                sh_w[off + k0] = f16::cast_from((u32_to_f32_magic(u0) - 3.5f32) * s);
                sh_w[off + k1] = f16::cast_from((u32_to_f32_magic(u1) - 3.5f32) * s);
            }
        } else if comptime!(fmt_id == 2u32) {
            let half = k0 / 16usize;
            let spr = scales_b[rq * bpr + blk];
            let wbv = plane_a[(rq * bpr + blk) * 2usize + half];
            let wrv = plane_b[(rq * bpr + blk) * 2usize + half];
            let sh = ((k0 % 16usize) * 2usize) as u32;
            #[unroll]
            for r in 0..4usize {
                let s = s_vec.extract(r);
                let sr = unpack_ue5m3(spr >> ((r * 8usize) as u32));
                let wb = vec4_extract(wbv, r) >> sh;
                let wr = vec4_extract(wrv, r) >> sh;
                let off = (r_loc0 + r) * 40usize;
                sh_w[off + k0] = f16::cast_from(
                    (u32_to_f32_magic(wb & 3u32) - 1.5f32) * s
                        + (u32_to_f32_magic(wr & 3u32) - 1.5f32) * sr,
                );
                sh_w[off + k1] = f16::cast_from(
                    (u32_to_f32_magic((wb >> 2u32) & 3u32) - 1.5f32) * s
                        + (u32_to_f32_magic((wr >> 2u32) & 3u32) - 1.5f32) * sr,
                );
            }
        } else if comptime!(fmt_id == 3u32) {
            let chunk = k0 / 8usize;
            let w4v = plane_a[(rq * bpr + blk) * 4usize + chunk];
            let w1v = plane_b[rq * bpr + blk];
            let sh4 = ((k0 % 8usize) * 4usize) as u32;
            let sh1 = k0 as u32;
            #[unroll]
            for r in 0..4usize {
                let s = s_vec.extract(r);
                let w4 = vec4_extract(w4v, r) >> sh4;
                let w1 = vec4_extract(w1v, r) >> sh1;
                let u0 = ((w4 & 15u32) << 1u32) | (w1 & 1u32);
                let u1 = (((w4 >> 4u32) & 15u32) << 1u32) | ((w1 >> 1u32) & 1u32);
                let off = (r_loc0 + r) * 40usize;
                sh_w[off + k0] = f16::cast_from((u32_to_f32_magic(u0) - 15.5f32) * s);
                sh_w[off + k1] = f16::cast_from((u32_to_f32_magic(u1) - 15.5f32) * s);
            }
        } else if comptime!(fmt_id == 4u32) {
            let chunk = k0 / 8usize;
            let w4v = plane_a[(rq * bpr + blk) * 4usize + chunk];
            let b2v = plane_b[(rq * bpr + blk) * 2usize + (k0 / 16usize)];
            let sh4 = ((k0 % 8usize) * 4usize) as u32;
            let sh2 = ((k0 % 16usize) * 2usize) as u32;
            #[unroll]
            for r in 0..4usize {
                let s = s_vec.extract(r);
                let w4 = vec4_extract(w4v, r) >> sh4;
                let b2 = vec4_extract(b2v, r) >> sh2;
                let u0 = ((w4 & 15u32) << 2u32) | (b2 & 3u32);
                let u1 = (((w4 >> 4u32) & 15u32) << 2u32) | ((b2 >> 2u32) & 3u32);
                let off = (r_loc0 + r) * 40usize;
                sh_w[off + k0] = f16::cast_from((u32_to_f32_magic(u0) - 31.5f32) * s);
                sh_w[off + k1] = f16::cast_from((u32_to_f32_magic(u1) - 31.5f32) * s);
            }
        } else {
            let chunk = k0 / 4usize;
            let vq = plane_a[(rq * bpr + blk) * 8usize + chunk];
            let sh = ((k0 % 4usize) * 8usize) as u32;
            #[unroll]
            for r in 0..4usize {
                let s = s_vec.extract(r);
                let w = vec4_extract(vq, r) >> sh;
                let off = (r_loc0 + r) * 40usize;
                sh_w[off + k0] = f16::cast_from(f32::cast_from(i8_low_to_i32(w)) * s);
                sh_w[off + k1] = f16::cast_from(f32::cast_from(i8_low_to_i32(w >> 8u32)) * s);
            }
        }
    }
}

/// Wave32 `64x64x32` Apple `8x8x8` CMMA kernel for all canonical `.dubu` UMA Row-Quad formats.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_uma_cmma8_64x64_metal_kernel(
    plane_a: &[Vector<u32, Const<4>>],
    plane_b: &[Vector<u32, Const<4>>],
    scales_a: &[u32],
    scales_b: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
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

    for blk in 0..bpr {
        crate::gemm::cmma8_load_x_64x32(
            x_rot, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32,
        );
        load_uma_tile_64x32_f16(
            plane_a, plane_b, scales_a, scales_b, &mut sh_w, blk, r_base, rows_u, bpr, tid, fmt_id,
        );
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

/// Decode one 16-element half (`half` in `0..2`) of a 32-element Row-Quad UMA weight block into
/// `sh_w[w_sh_off..w_sh_off + 16]` as `f16`, matching `gemm_uma_wmma_tile64_k64_kernel` and `tile32_k64`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn dequant_uma_half_f16(
    plane_a: &[u32],
    plane_b: &[u32],
    scales_a: &[u32],
    scales_b: &[u32],
    sh_w: &mut Shared<[f16]>,
    row_valid: bool,
    rq: usize,
    r_in_q: usize,
    bpr: usize,
    blk_idx: usize,
    half: usize,
    w_sh_off: usize,
    #[comptime] fmt_id: u32,
) {
    if row_valid {
        let sc_bpr = if comptime!(fmt_id == 6u32) {
            bpr / 2usize
        } else {
            bpr
        };
        let sc_idx = if comptime!(fmt_id == 6u32) {
            blk_idx / 2usize
        } else {
            blk_idx
        };
        let sc_sh = (r_in_q * 8usize) as u32;
        let s = unpack_ue5m3(scales_a[rq * sc_bpr + sc_idx] >> sc_sh);
        let blk_base = rq * bpr + blk_idx;
        if comptime!(fmt_id == 0u32 || fmt_id == 6u32) {
            let w = plane_a[(blk_base * 2usize + half) * 4usize + r_in_q];
            let bias = -1.5f32 * s;
            #[unroll]
            for i in 0..16usize {
                let u = (w >> ((i * 2usize) as u32)) & 3u32;
                sh_w[w_sh_off + i] = f16::cast_from(fma(u32_to_f32_magic(u), s, bias));
            }
        } else if comptime!(fmt_id == 1u32) {
            let w2 = plane_a[(blk_base * 2usize + half) * 4usize + r_in_q];
            let w1 = plane_b[blk_base * 4usize + r_in_q] >> ((half * 16usize) as u32);
            let bias = -3.5f32 * s;
            #[unroll]
            for i in 0..16usize {
                let u =
                    (((w2 >> ((i * 2usize) as u32)) & 3u32) << 1u32) | ((w1 >> (i as u32)) & 1u32);
                sh_w[w_sh_off + i] = f16::cast_from(fma(u32_to_f32_magic(u), s, bias));
            }
        } else if comptime!(fmt_id == 2u32) {
            let sr = unpack_ue5m3(scales_b[blk_base] >> sc_sh);
            let wb = plane_a[(blk_base * 2usize + half) * 4usize + r_in_q];
            let wr = plane_b[(blk_base * 2usize + half) * 4usize + r_in_q];
            let bias = -1.5f32 * (s + sr);
            #[unroll]
            for i in 0..16usize {
                let sh = (i * 2usize) as u32;
                let ub = (wb >> sh) & 3u32;
                let ur = (wr >> sh) & 3u32;
                sh_w[w_sh_off + i] = f16::cast_from(fma(
                    u32_to_f32_magic(ub),
                    s,
                    fma(u32_to_f32_magic(ur), sr, bias),
                ));
            }
        } else if comptime!(fmt_id == 3u32) {
            let m1 = plane_b[blk_base * 4usize + r_in_q] >> ((half * 16usize) as u32);
            let bias = -15.5f32 * s;
            #[unroll]
            for c in 0..2usize {
                let w4 = plane_a[(blk_base * 4usize + half * 2usize + c) * 4usize + r_in_q];
                let c_off = c * 8usize;
                #[unroll]
                for j in 0..8usize {
                    let u = (((w4 >> ((j * 4usize) as u32)) & 15u32) << 1u32)
                        | ((m1 >> ((c_off + j) as u32)) & 1u32);
                    sh_w[w_sh_off + c_off + j] = f16::cast_from(fma(u32_to_f32_magic(u), s, bias));
                }
            }
        } else if comptime!(fmt_id == 4u32) {
            let b2_w = plane_b[(blk_base * 2usize + half) * 4usize + r_in_q];
            let bias = -31.5f32 * s;
            #[unroll]
            for c in 0..2usize {
                let w4 = plane_a[(blk_base * 4usize + half * 2usize + c) * 4usize + r_in_q];
                let c_off = c * 8usize;
                #[unroll]
                for j in 0..8usize {
                    let b4 = (w4 >> ((j * 4usize) as u32)) & 15u32;
                    let b2 = (b2_w >> (((c_off + j) * 2usize) as u32)) & 3u32;
                    sh_w[w_sh_off + c_off + j] =
                        f16::cast_from(fma(u32_to_f32_magic((b4 << 2u32) | b2), s, bias));
                }
            }
        } else {
            #[unroll]
            for c in 0..4usize {
                let wq = plane_a[(blk_base * 8usize + half * 4usize + c) * 4usize + r_in_q];
                let c_off = c * 4usize;
                #[unroll]
                for j in 0..4usize {
                    let qi = i8_low_to_i32(wq >> ((j * 8usize) as u32));
                    sh_w[w_sh_off + c_off + j] = f16::cast_from(f32::cast_from(qi) * s);
                }
            }
        }
    } else {
        let z = f16::new(0.0f32);
        #[unroll]
        for i in 0..16usize {
            sh_w[w_sh_off + i] = z;
        }
    }
}

/// 16-wave/CU (`21,504 B` LDS -> 2 WGs/CU, `CubeDim=256`) `K_tile = 64` WMMA (`64 x 64`)
/// prefill GEMM for all canonical `.dubu` UMA Row-Quad formats (`U2_I8`, `U2_I8_64`, `U3_SLICED`,
/// `U_RES24`, `U_PROG45`, `U_PROG46`, `U8_H`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_uma_wmma_tile64_k64_kernel(
    plane_a: &[u32],
    plane_b: &[u32],
    scales_a: &[u32],
    scales_b: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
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

    let t_in_pass = tid / 16usize;
    let k_v = tid % 16usize;

    let r_loc = tid / 4usize;
    let w_k = tid % 4usize;
    let blk_sub = w_k / 2usize;
    let half = w_k % 2usize;
    let gr = r_base + r_loc;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let r_in_q = gr & 3usize;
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
        dequant_uma_half_f16(
            plane_a, plane_b, scales_a, scales_b, &mut sh_w, row_valid, rq, r_in_q, bpr, blk_idx,
            half, w_sh_off, fmt_id,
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

/// 16-wave/CU (`30,208 B` LDS -> 2 WGs/CU, `CubeDim=256`) `64 x 128 x 64` WMMA
/// prefill GEMM for all canonical `.dubu` UMA Row-Quad formats (`U2_I8`, `U2_I8_64`, `U3_SLICED`,
/// `U_RES24`, `U_PROG45`, `U_PROG46`, `U8_H`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_uma_wmma_64x128_k64_kernel(
    plane_a: &[u32],
    plane_b: &[u32],
    scales_a: &[u32],
    scales_b: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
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
    let r_in_q0 = gr0 & 3usize;
    let w_sh0 = r_loc0 * 68usize + w_k * 16usize;

    let gr1 = r_base + r_loc1;
    let v1 = gr1 < rows_u;
    let rq1 = gr1 / 4usize;
    let r_in_q1 = gr1 & 3usize;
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
        dequant_uma_half_f16(
            plane_a, plane_b, scales_a, scales_b, &mut sh_w, v0, rq0, r_in_q0, bpr, blk_idx, half,
            w_sh0, fmt_id,
        );
        dequant_uma_half_f16(
            plane_a, plane_b, scales_a, scales_b, &mut sh_w, v1, rq1, r_in_q1, bpr, blk_idx, half,
            w_sh1, fmt_id,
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

/// High-occupancy `32x32x64` WMMA (`12,800 B` LDS -> 4 WGs/CU) for small-row/small-grid
/// `.dubu` UMA Row-Quad GEMMs.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_uma_wmma_tile32_k64_kernel(
    plane_a: &[u32],
    plane_b: &[u32],
    scales_a: &[u32],
    scales_b: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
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
    let r_in_q = gr & 3usize;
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
        dequant_uma_half_f16(
            plane_a, plane_b, scales_a, scales_b, &mut sh_w, row_valid, rq, r_in_q, bpr, blk_idx,
            half, w_sh_off, fmt_id,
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

/// Zero-bank-conflict `128x128x32` (`stride=36`, `26,624 B` LDS -> 2 WGs/CU, `1.333` exec/load)
/// WMMA prefill GEMM for canonical UMA Row-Quad formats: ALL 256 threads active, direct `&[u32]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_uma_wmma_128x128_k32_kernel(
    plane_a: &[u32],
    plane_b: &[u32],
    scales_a: &[u32],
    scales_b: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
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
    let r_in_q = gr & 3usize;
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

        dequant_uma_half_f16(
            plane_a, plane_b, scales_a, scales_b, &mut sh_w, row_valid, rq, r_in_q, bpr, blk, half,
            w_sh_off, fmt_id,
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
pub(super) fn launch_gemm_uma(
    dev: &UmaDevice,
    plane_a: &GpuBuffer,
    plane_b: &GpuBuffer,
    scales_a: &GpuBuffer,
    scales_b: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    fmt_id: u32,
) {
    if batch >= 192
        && rows >= 128
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.plane_size_min >= 32
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
    {
        let wgs_128 = rows.div_ceil(128) * batch.div_ceil(128);
        if wgs_128 >= 24 {
            let tiles_r = (rows as u32).div_ceil(128).max(1);
            let tiles_t = (batch as u32).div_ceil(128).max(1);
            unsafe {
                gemm_uma_wmma_128x128_k32_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(tiles_r, tiles_t, 1),
                    CubeDim::new_1d(256),
                    plane_a.as_arg(),
                    plane_b.as_arg(),
                    scales_a.as_arg(),
                    scales_b.as_arg(),
                    x_rot.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    batch as u32,
                    fmt_id,
                );
            }
            dev.record_launch();
            return;
        }
    }
    if batch >= 16
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.plane_size_min >= 32
        && cols.is_multiple_of(64)
        && x_rot.len.is_multiple_of(4)
        && plane_a.len.is_multiple_of(4)
        && plane_b.len.is_multiple_of(4)
    {
        if rows >= 128 && batch >= 64 {
            let wgs_64x128 = rows.div_ceil(128) * batch.div_ceil(64);
            if wgs_64x128 >= 40 {
                let tiles_r = (rows as u32).div_ceil(128).max(1);
                let tiles_t = (batch as u32).div_ceil(64).max(1);
                unsafe {
                    gemm_uma_wmma_64x128_k64_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static(tiles_r, tiles_t, 1),
                        CubeDim::new_1d(256),
                        plane_a.as_arg(),
                        plane_b.as_arg(),
                        scales_a.as_arg(),
                        scales_b.as_arg(),
                        x_rot.as_vec4_arg(),
                        out.as_arg(),
                        rows as u32,
                        cols as u32,
                        batch as u32,
                        fmt_id,
                    );
                }
                dev.record_launch();
                return;
            }
        }
        let wgs_64 = rows.div_ceil(64) * batch.div_ceil(64);
        if wgs_64 < 64 {
            let tiles_r = (rows as u32).div_ceil(32).max(1);
            let tiles_t = (batch as u32).div_ceil(32).max(1);
            unsafe {
                gemm_uma_wmma_tile32_k64_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(tiles_r, tiles_t, 1),
                    CubeDim::new_1d(128),
                    plane_a.as_arg(),
                    plane_b.as_arg(),
                    scales_a.as_arg(),
                    scales_b.as_arg(),
                    x_rot.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    batch as u32,
                    fmt_id,
                );
            }
            dev.record_launch();
            return;
        }
        let tiles_r = (rows as u32).div_ceil(64).max(1);
        let tiles_t = (batch as u32).div_ceil(64).max(1);
        unsafe {
            gemm_uma_wmma_tile64_k64_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(tiles_r, tiles_t, 1),
                CubeDim::new_1d(256),
                plane_a.as_arg(),
                plane_b.as_arg(),
                scales_a.as_arg(),
                scales_b.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
                fmt_id,
            );
        }
        dev.record_launch();
    } else if dev.supports_cmma_f16_f32 && dev.plane_size_min >= 32 && cols.is_multiple_of(32) {
        let tiles_r = (rows as u32).div_ceil(64).max(1);
        let tiles_t = (batch as u32).div_ceil(64).max(1);
        unsafe {
            gemm_uma_wmma_tile16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(tiles_r, tiles_t, 1),
                CubeDim::new_1d(128),
                plane_a.as_vec4_arg(),
                plane_b.as_vec4_arg(),
                scales_a.as_arg(),
                scales_b.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
                fmt_id,
            );
        }
        dev.record_launch();
    } else if !dev.supports_cmma_f16_f32
        && dev.supports_cmma8_f16_f32
        && dev.profile.plane_dim == 32
        && cols.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
    {
        // Note: on Apple M5 (`dev.supports_metal4_tensor_ops`), dispatch uses `cmma8`
        // until CubeCL exposes Metal 4 `cooperative_tensor` intrinsics.
        let tiles_r = (rows as u32).div_ceil(64).max(1);
        let tiles_t = (batch as u32).div_ceil(64).max(1);
        unsafe {
            gemm_uma_cmma8_64x64_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(tiles_r, tiles_t, 1),
                CubeDim::new_1d(256),
                plane_a.as_vec4_arg(),
                plane_b.as_vec4_arg(),
                scales_a.as_arg(),
                scales_b.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
                fmt_id,
            );
        }
        dev.record_launch();
    } else if cols.is_multiple_of(32) && x_rot.len.is_multiple_of(4) {
        let tiles_r = (rows as u32).div_ceil(64).max(1);
        let tiles_t = (batch as u32).div_ceil(64).max(1);
        unsafe {
            gemm_uma_tiled_f32_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(tiles_r, tiles_t, 1),
                CubeDim::new_1d(128),
                plane_a.as_vec4_arg(),
                plane_b.as_vec4_arg(),
                scales_a.as_arg(),
                scales_b.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
                fmt_id,
            );
        }
        dev.record_launch();
    } else {
        let tiles_r = (rows as u32).div_ceil(32).max(1);
        let tiles_t = (batch as u32).div_ceil(32).max(1);
        unsafe {
            gemm_uma_tiled_f32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(tiles_r, tiles_t, 1),
                CubeDim::new_1d(256),
                plane_a.as_vec4_arg(),
                plane_b.as_vec4_arg(),
                scales_a.as_arg(),
                scales_b.as_arg(),
                x_rot.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
                fmt_id,
            );
        }
        dev.record_launch();
    }
}

/// Fused `64x64x64` (`30,208 B` LDS -> 2 WGs/CU) WMMA `gate + up + SwiGLU (+ optional FWHT)`
/// prefill kernel for canonical UMA Row-Quad formats (`U2_I8`, `U3_SLICED`, `U_RES24`, `U_PROG45`, `U_PROG46`, `U8_H`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn gemm_uma_gate_up_swiglu_wmma_w32_kernel(
    g_a: &[u32],
    g_b: &[u32],
    g_sa: &[u32],
    g_sb: &[u32],
    u_a: &[u32],
    u_b: &[u32],
    u_sa: &[u32],
    u_sb: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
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
    let r_in_q = gr & 3usize;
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
        dequant_uma_half_f16(
            g_a, g_b, g_sa, g_sb, &mut sh_w, row_valid, rq, r_in_q, bpr, blk_idx, half, w_sh_g,
            fmt_id,
        );
        dequant_uma_half_f16(
            u_a, u_b, u_sa, u_sb, &mut sh_w, row_valid, rq, r_in_q, bpr, blk_idx, half, w_sh_u,
            fmt_id,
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
/// fused `gate + up + SwiGLU (+ optional FWHT)` WMMA kernel for canonical UMA Row-Quad formats.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn gemm_uma_gate_up_swiglu_wmma_128x64_w32_kernel(
    g_a: &[u32],
    g_b: &[u32],
    g_sa: &[u32],
    g_sb: &[u32],
    u_a: &[u32],
    u_b: &[u32],
    u_sa: &[u32],
    u_sb: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fmt_id: u32,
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
    let r_in_q = gr & 3usize;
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
            dequant_uma_half_f16(
                u_a, u_b, u_sa, u_sb, &mut sh_w, row_valid, rq, r_in_q, bpr, blk, half, w_sh_off,
                fmt_id,
            );
        } else {
            dequant_uma_half_f16(
                g_a, g_b, g_sa, g_sb, &mut sh_w, row_valid, rq, r_in_q, bpr, blk, half, w_sh_off,
                fmt_id,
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
pub fn gemm_uma_gate_up_swiglu_wmma(
    dev: &UmaDevice,
    g_a: &GpuBuffer,
    g_b: &GpuBuffer,
    g_sa: &GpuBuffer,
    g_sb: &GpuBuffer,
    u_a: &GpuBuffer,
    u_b: &GpuBuffer,
    u_sa: &GpuBuffer,
    u_sb: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    fmt_id: u32,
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
    let tiles_r = (rows as u32).div_ceil(64).max(1);
    if batch >= 128 {
        let tiles_t = (batch as u32).div_ceil(128).max(1);
        unsafe {
            gemm_uma_gate_up_swiglu_wmma_128x64_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(tiles_r, tiles_t, 1),
                CubeDim::new_1d(256),
                g_a.as_arg(),
                g_b.as_arg(),
                g_sa.as_arg(),
                g_sb.as_arg(),
                u_a.as_arg(),
                u_b.as_arg(),
                u_sa.as_arg(),
                u_sb.as_arg(),
                x_rot.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                batch as u32,
                fmt_id,
                fuse_fwht,
            );
        }
        dev.record_launch();
        return true;
    }
    if !cols.is_multiple_of(64) {
        return false;
    }
    let tiles_t = (batch as u32).div_ceil(64).max(1);
    unsafe {
        gemm_uma_gate_up_swiglu_wmma_w32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(tiles_r, tiles_t, 1),
            CubeDim::new_1d(256),
            g_a.as_arg(),
            g_b.as_arg(),
            g_sa.as_arg(),
            g_sb.as_arg(),
            u_a.as_arg(),
            u_b.as_arg(),
            u_sa.as_arg(),
            u_sb.as_arg(),
            x_rot.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            batch as u32,
            fmt_id,
            fuse_fwht,
        );
    }
    dev.record_launch();
    true
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_u2_i8(
    dev: &UmaDevice,
    plane_b2: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    launch_gemm_uma(
        dev, plane_b2, plane_b2, scales, scales, x_rot, out, batch, rows, cols, 0,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_u2_i8_64(
    dev: &UmaDevice,
    plane_b2: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    launch_gemm_uma(
        dev, plane_b2, plane_b2, scales, scales, x_rot, out, batch, rows, cols, 6,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_u3_sliced(
    dev: &UmaDevice,
    plane_b2: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    launch_gemm_uma(
        dev, plane_b2, plane_b1, scales, scales, x_rot, out, batch, rows, cols, 1,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_uspq3_ldlq(
    dev: &UmaDevice,
    plane_b2: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    outliers: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    gemm_u3_sliced(
        dev, plane_b2, plane_b1, scales, x_rot, out, batch, rows, cols,
    );
    launch_uspq3_ldlq_outlier_add(
        dev, outliers, x_rot, out, rows, cols, batch, false, outliers, x_rot,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_ures24(
    dev: &UmaDevice,
    plane_base: &GpuBuffer,
    scales_base: &GpuBuffer,
    plane_res: &GpuBuffer,
    scales_res: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    launch_gemm_uma(
        dev,
        plane_base,
        plane_res,
        scales_base,
        scales_res,
        x_rot,
        out,
        batch,
        rows,
        cols,
        2,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_uprog45(
    dev: &UmaDevice,
    plane_b4: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    launch_gemm_uma(
        dev, plane_b4, plane_b1, scales, scales, x_rot, out, batch, rows, cols, 3,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_uprog46(
    dev: &UmaDevice,
    plane_b4: &GpuBuffer,
    plane_b2: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    launch_gemm_uma(
        dev, plane_b4, plane_b2, scales, scales, x_rot, out, batch, rows, cols, 4,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_u8_h(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    launch_gemm_uma(
        dev, qs, qs, scales, scales, x_rot, out, batch, rows, cols, 5,
    );
}
