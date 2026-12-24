use super::super::formats_gemv::*;
use super::super::uprog24_gemm::*;
use super::super::*;
use half::f16;

// 8. Register-to-Tile Prefill GEMM (`16x16x16` WMMA + Portable F32 Tiled)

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
pub(crate) fn load_rq_block32_row(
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
/// Split-Wave64 `64`-thread zero-spill Row-Quad `64x32` dequantizer for `128`-thread
/// `64x64x32` tiled `vec4` GEMM. Threads `0..64` (Wave 0) decode `16` Row-Quads x `4` 8-col
/// chunks into `buf_w[k * 16 + mg]`, loading scales/plane_b once per 8 columns while Wave 1
/// (`tid 64..128`) concurrently loads activations into `buf_x`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_rq_tile_vec4_64t(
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
/// Cooperative 256-thread zero-spill Row-Quad `64x32` dequantizer into `sh_w[row * 40 + k]` (`f16`).
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_rq_tile_64x32_f16(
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
        let z = f16::new(0.0);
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
/// Branchless 256-thread Row-Quad `64x32` dequantizer into `sh_w[row * 40 + k]` (`f16`).
/// Each thread owns 1 row and 8 contiguous columns (`kc = 0..3`), reading scalar `u32`
/// plane words directly to eliminate `vec4_extract` branches and cross-row bank conflicts.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_rq_tile_64x32_f16_u32(
    plane_a: &[u32],
    plane_b: &[u32],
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
    let r_loc = tid / 4usize;
    let kc = tid % 4usize;
    let k_base = kc * 8usize;
    let gr = r_base + r_loc;
    let sh_off = r_loc * 40usize + k_base;
    if gr >= rows_u {
        let z = f16::new(0.0);
        #[unroll]
        for i in 0..8usize {
            sh_w[sh_off + i] = z;
        }
    } else {
        let rq = gr / 4usize;
        let r_in_q = gr & 3usize;
        let sc_sh = (r_in_q * 8usize) as u32;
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
        let s = unpack_ue5m3(scales_a[rq * sc_bpr + sc_idx] >> sc_sh);
        let blk_base = rq * bpr + blk;
        let half = kc / 2usize;
        let sh2_base = (kc % 2usize) * 16usize;
        if comptime!(fmt_id == 0u32 || fmt_id == 6u32) {
            let w = plane_a[(blk_base * 2usize + half) * 4usize + r_in_q] >> (sh2_base as u32);
            let bias = -1.5f32 * s;
            #[unroll]
            for i in 0..8usize {
                let u = (w >> ((i * 2usize) as u32)) & 3u32;
                sh_w[sh_off + i] = f16::cast_from(fma(u32_to_f32_magic(u), s, bias));
            }
        } else if comptime!(fmt_id == 1u32) {
            let w2 = plane_a[(blk_base * 2usize + half) * 4usize + r_in_q] >> (sh2_base as u32);
            let w1 = plane_b[blk_base * 4usize + r_in_q] >> (k_base as u32);
            let bias = -3.5f32 * s;
            #[unroll]
            for i in 0..8usize {
                let u =
                    (((w2 >> ((i * 2usize) as u32)) & 3u32) << 1u32) | ((w1 >> (i as u32)) & 1u32);
                sh_w[sh_off + i] = f16::cast_from(fma(u32_to_f32_magic(u), s, bias));
            }
        } else if comptime!(fmt_id == 2u32) {
            let sr = unpack_ue5m3(scales_b[blk_base] >> sc_sh);
            let wb = plane_a[(blk_base * 2usize + half) * 4usize + r_in_q] >> (sh2_base as u32);
            let wr = plane_b[(blk_base * 2usize + half) * 4usize + r_in_q] >> (sh2_base as u32);
            let bias = -1.5f32 * (s + sr);
            #[unroll]
            for i in 0..8usize {
                let sh = (i * 2usize) as u32;
                let ub = (wb >> sh) & 3u32;
                let ur = (wr >> sh) & 3u32;
                sh_w[sh_off + i] = f16::cast_from(fma(
                    u32_to_f32_magic(ub),
                    s,
                    fma(u32_to_f32_magic(ur), sr, bias),
                ));
            }
        } else if comptime!(fmt_id == 3u32) {
            let w4 = plane_a[(blk_base * 4usize + kc) * 4usize + r_in_q];
            let w1 = plane_b[blk_base * 4usize + r_in_q] >> (k_base as u32);
            let bias = -15.5f32 * s;
            #[unroll]
            for i in 0..8usize {
                let u =
                    (((w4 >> ((i * 4usize) as u32)) & 15u32) << 1u32) | ((w1 >> (i as u32)) & 1u32);
                sh_w[sh_off + i] = f16::cast_from(fma(u32_to_f32_magic(u), s, bias));
            }
        } else if comptime!(fmt_id == 4u32) {
            let w4 = plane_a[(blk_base * 4usize + kc) * 4usize + r_in_q];
            let b2 = plane_b[(blk_base * 2usize + half) * 4usize + r_in_q] >> (sh2_base as u32);
            let bias = -31.5f32 * s;
            #[unroll]
            for i in 0..8usize {
                let b4 = (w4 >> ((i * 4usize) as u32)) & 15u32;
                let lo2 = (b2 >> ((i * 2usize) as u32)) & 3u32;
                sh_w[sh_off + i] =
                    f16::cast_from(fma(u32_to_f32_magic((b4 << 2u32) | lo2), s, bias));
            }
        } else {
            #[unroll]
            for q_sub in 0..2usize {
                let wq = plane_a[(blk_base * 8usize + kc * 2usize + q_sub) * 4usize + r_in_q];
                let col_off = sh_off + q_sub * 4usize;
                #[unroll]
                for j in 0..4usize {
                    let qi = i8_low_to_i32(wq >> ((j * 8usize) as u32));
                    sh_w[col_off + j] = f16::cast_from(f32::cast_from(qi) * s);
                }
            }
        }
    }
}
/// Decode one 16-element half (`half` in `0..2`) of a 32-element Row-Quad UMA weight block into
/// `sh_w[w_sh_off..w_sh_off + 16]` as `f16`, matching `gemm_rq_wmma_tile64_k64_kernel` and `tile32_k64`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dequant_rq_half_f16(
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
                sh_w[w_sh_off + i] = f16::cast_from(fma(f32::cast_from(u), s, bias));
            }
        } else if comptime!(fmt_id == 1u32) {
            let w2 = plane_a[(blk_base * 2usize + half) * 4usize + r_in_q];
            let w1 = plane_b[blk_base * 4usize + r_in_q] >> ((half * 16usize) as u32);
            let bias = -3.5f32 * s;
            #[unroll]
            for i in 0..16usize {
                let u =
                    (((w2 >> ((i * 2usize) as u32)) & 3u32) << 1u32) | ((w1 >> (i as u32)) & 1u32);
                sh_w[w_sh_off + i] = f16::cast_from(fma(f32::cast_from(u), s, bias));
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
                    f32::cast_from(ub),
                    s,
                    fma(f32::cast_from(ur), sr, bias),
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
                    sh_w[w_sh_off + c_off + j] = f16::cast_from(fma(f32::cast_from(u), s, bias));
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
                        f16::cast_from(fma(f32::cast_from((b4 << 2u32) | b2), s, bias));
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
        let z = f16::new(0.0);
        #[unroll]
        for i in 0..16usize {
            sh_w[w_sh_off + i] = z;
        }
    }
}
