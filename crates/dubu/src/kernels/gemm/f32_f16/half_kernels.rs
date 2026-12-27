use super::super::tile_helpers::*;
use super::super::*;
use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use crate::kernels::q4k_scales::unpack_q4k_compact_sub;
use half::f16;

/// Single-wave (`CubeDim = 64`) native `f16` `64x64x32` (`TM=8, TN=8`) GEMM for `Q4_0 SoA` (`is_q4=true`) and `Q8_0 SoA` (`is_q4=false`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_64x64_q_f16_kernel(
    qs: &[u32],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] is_q4: bool,
) {
    let tid = UNIT_POS_X as usize;
    let m_base = (CUBE_POS_X as usize) * BLK64_N;
    let b_base = (CUBE_POS_Y as usize) * BLK64_M;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let qs_stride = qs_row_stride_u32 as usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let vec4_cols = cols_u / 4usize;
    let blocks_per_row = cols_u / 32usize;

    let mut buf_w = Shared::<[Vector<f16, Const<4>>]>::new_slice(512usize);
    let mut buf_x = Shared::<[Vector<f16, Const<4>>]>::new_slice(512usize);

    let mut c00 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c01 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c02 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c03 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c04 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c05 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c06 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c07 = Vector::<f32, Const<4>>::new(0.0f32);

    let mut c10 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c11 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c12 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c13 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c14 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c15 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c16 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c17 = Vector::<f32, Const<4>>::new(0.0f32);

    let mg = tid / 4usize;
    let kc = tid % 4usize;
    let gm0 = m_base + mg * 4usize;
    let gm1 = gm0 + 1usize;
    let gm2 = gm0 + 2usize;
    let gm3 = gm0 + 3usize;

    let th_r = tid % 8usize;
    let th_c = tid / 8usize;
    let mg0 = th_r * 2usize;
    let mg1 = mg0 + 1usize;
    let bg0 = th_c * 2usize;
    let bg1 = bg0 + 1usize;
    let eight_v = Vector::<f16, Const<4>>::new(f16::new(8.0));
    let zero_h = f16::new(0.0);
    let h256 = f16::new(256.0);

    for blk in 0..blocks_per_row {
        load_x_tile_64x32_f16(x, &mut buf_x, blk, b_base, batch_u, vec4_cols, tid);

        let d0 = if gm0 < rows_u {
            scales[gm0 * spr_f16 + blk]
        } else {
            zero_h
        };
        let d1 = if gm1 < rows_u {
            scales[gm1 * spr_f16 + blk]
        } else {
            zero_h
        };
        let d2 = if gm2 < rows_u {
            scales[gm2 * spr_f16 + blk]
        } else {
            zero_h
        };
        let d3 = if gm3 < rows_u {
            scales[gm3 * spr_f16 + blk]
        } else {
            zero_h
        };
        let d_vec = pack_f16_vec4(d0, d1, d2, d3);

        if is_q4 {
            let q_off = blk * 4usize + kc;
            let q0 = if gm0 < rows_u {
                qs[gm0 * blocks_per_row * 4usize + q_off]
            } else {
                0u32
            };
            let q1 = if gm1 < rows_u {
                qs[gm1 * blocks_per_row * 4usize + q_off]
            } else {
                0u32
            };
            let q2 = if gm2 < rows_u {
                qs[gm2 * blocks_per_row * 4usize + q_off]
            } else {
                0u32
            };
            let q3 = if gm3 < rows_u {
                qs[gm3 * blocks_per_row * 4usize + q_off]
            } else {
                0u32
            };
            let k_lo_base = kc * 4usize;

            #[unroll]
            for byte_i in 0..4usize {
                let sh = (byte_i * 8usize) as u32;
                let b0 = (q0 >> sh) & 0xFFu32;
                let b1 = (q1 >> sh) & 0xFFu32;
                let b2 = (q2 >> sh) & 0xFFu32;
                let b3 = (q3 >> sh) & 0xFFu32;
                let v_lo = pack_f16_vec4(
                    f16::cast_from(b0 & 0x0Fu32),
                    f16::cast_from(b1 & 0x0Fu32),
                    f16::cast_from(b2 & 0x0Fu32),
                    f16::cast_from(b3 & 0x0Fu32),
                );
                let v_hi = pack_f16_vec4(
                    f16::cast_from(b0 >> 4u32),
                    f16::cast_from(b1 >> 4u32),
                    f16::cast_from(b2 >> 4u32),
                    f16::cast_from(b3 >> 4u32),
                );
                let k_lo = k_lo_base + byte_i;
                buf_w[k_lo * 16usize + mg] = (v_lo - eight_v) * d_vec;
                buf_w[(k_lo + 16usize) * 16usize + mg] = (v_hi - eight_v) * d_vec;
            }
        } else {
            let k_base = kc * 8usize;
            #[unroll]
            for sub in 0..2usize {
                let q_off = blk * 8usize + kc * 2usize + sub;
                let q0 = if gm0 < rows_u {
                    qs[gm0 * qs_stride + q_off]
                } else {
                    0u32
                };
                let q1 = if gm1 < rows_u {
                    qs[gm1 * qs_stride + q_off]
                } else {
                    0u32
                };
                let q2 = if gm2 < rows_u {
                    qs[gm2 * qs_stride + q_off]
                } else {
                    0u32
                };
                let q3 = if gm3 < rows_u {
                    qs[gm3 * qs_stride + q_off]
                } else {
                    0u32
                };
                #[unroll]
                for byte_i in 0..4usize {
                    let sh = (byte_i * 8usize) as u32;
                    let b0 = (q0 >> sh) & 0xFFu32;
                    let b1 = (q1 >> sh) & 0xFFu32;
                    let b2 = (q2 >> sh) & 0xFFu32;
                    let b3 = (q3 >> sh) & 0xFFu32;
                    let vq = pack_f16_vec4(
                        select(b0 >= 128u32, f16::cast_from(b0) - h256, f16::cast_from(b0)),
                        select(b1 >= 128u32, f16::cast_from(b1) - h256, f16::cast_from(b1)),
                        select(b2 >= 128u32, f16::cast_from(b2) - h256, f16::cast_from(b2)),
                        select(b3 >= 128u32, f16::cast_from(b3) - h256, f16::cast_from(b3)),
                    );
                    buf_w[(k_base + sub * 4usize + byte_i) * 16usize + mg] = vq * d_vec;
                }
            }
        }
        sync_cube();

        let mut k = 0usize;
        while k < BLK64_K {
            #[unroll]
            for dk in 0..4usize {
                let kk = k + dk;
                let w0 = unpack_f16_vec4(buf_w[kk * 16usize + mg0]);
                let w1 = unpack_f16_vec4(buf_w[kk * 16usize + mg1]);
                let x0 = unpack_f16_vec4(buf_x[kk * 16usize + bg0]);
                let x1 = unpack_f16_vec4(buf_x[kk * 16usize + bg1]);

                let xv0 = Vector::new(x0.extract(0usize));
                let xv1 = Vector::new(x0.extract(1usize));
                let xv2 = Vector::new(x0.extract(2usize));
                let xv3 = Vector::new(x0.extract(3usize));
                let xv4 = Vector::new(x1.extract(0usize));
                let xv5 = Vector::new(x1.extract(1usize));
                let xv6 = Vector::new(x1.extract(2usize));
                let xv7 = Vector::new(x1.extract(3usize));

                c00 = fma(w0, xv0, c00);
                c01 = fma(w0, xv1, c01);
                c02 = fma(w0, xv2, c02);
                c03 = fma(w0, xv3, c03);
                c04 = fma(w0, xv4, c04);
                c05 = fma(w0, xv5, c05);
                c06 = fma(w0, xv6, c06);
                c07 = fma(w0, xv7, c07);

                c10 = fma(w1, xv0, c10);
                c11 = fma(w1, xv1, c11);
                c12 = fma(w1, xv2, c12);
                c13 = fma(w1, xv3, c13);
                c14 = fma(w1, xv4, c14);
                c15 = fma(w1, xv5, c15);
                c16 = fma(w1, xv6, c16);
                c17 = fma(w1, xv7, c17);
            }
            k += 4usize;
        }
        sync_cube();
    }

    let m_out0 = m_base + mg0 * 4usize;
    let m_out1 = m_base + mg1 * 4usize;
    let b_out0 = b_base + bg0 * 4usize;
    let b_out1 = b_base + bg1 * 4usize;
    store_tile_64x64_f32(
        out, b_out0, m_out0, batch_u, rows_u, c00, c01, c02, c03, c04, c05, c06, c07,
    );
    store_tile_64x64_f32(
        out, b_out0, m_out1, batch_u, rows_u, c10, c11, c12, c13, c14, c15, c16, c17,
    );
    let _ = b_out1;
}
#[cube]
pub(crate) fn unpack_f16_vec4(v: Vector<f16, Const<4>>) -> Vector<f32, Const<4>> {
    let mut out = Vector::<f32, Const<4>>::empty();
    out.insert(0usize, f32::cast_from(v.extract(0usize)));
    out.insert(1usize, f32::cast_from(v.extract(1usize)));
    out.insert(2usize, f32::cast_from(v.extract(2usize)));
    out.insert(3usize, f32::cast_from(v.extract(3usize)));
    out
}
/// Single-wave (`CubeDim = 64`) native `f16` `64x64x32` (`TM=8, TN=8`) GEMM for `Q4_K SoA` with FP32 accumulators.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_64x64_q4k_f16_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] compact: bool,
) {
    let tid = UNIT_POS_X as usize;
    let m_base = (CUBE_POS_X as usize) * BLK64_N;
    let b_base = (CUBE_POS_Y as usize) * BLK64_M;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let sb_per_row = cols_u / 256usize;
    let blocks_per_row = cols_u / 32usize;
    let qs_stride = sb_per_row * 32usize;
    let compact_sm_row = sb_per_row * 5usize;
    let vec4_cols = cols_u / 4usize;

    let mut buf_w = Shared::<[Vector<f16, Const<4>>]>::new_slice(512usize);
    let mut buf_x = Shared::<[Vector<f16, Const<4>>]>::new_slice(512usize);

    let mut c00 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c01 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c02 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c03 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c04 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c05 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c06 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c07 = Vector::<f32, Const<4>>::new(0.0f32);

    let mut c10 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c11 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c12 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c13 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c14 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c15 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c16 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c17 = Vector::<f32, Const<4>>::new(0.0f32);

    let mg = tid / 4usize;
    let kc = tid % 4usize;
    let gm0 = m_base + mg * 4usize;
    let gm1 = gm0 + 1usize;
    let gm2 = gm0 + 2usize;
    let gm3 = gm0 + 3usize;

    let th_r = tid % 8usize;
    let th_c = tid / 8usize;
    let mg0 = th_r * 2usize;
    let mg1 = mg0 + 1usize;
    let bg0 = th_c * 2usize;
    let bg1 = bg0 + 1usize;
    let zero_h = f16::new(0.0);
    let k_base = kc * 8usize;

    for blk in 0..blocks_per_row {
        load_x_tile_64x32_f16(x, &mut buf_x, blk, b_base, batch_u, vec4_cols, tid);

        let sb = blk / 8usize;
        let kt = blk % 8usize;
        let chunk = kt / 2usize;
        let use_hi = (kt % 2usize) != 0usize;

        let (d0_f, m0_f) = if gm0 < rows_u {
            if compact {
                unpack_q4k_compact_sub(scales_mins, gm0 * compact_sm_row + sb * 5usize, kt)
            } else {
                let sm = scales_mins[gm0 * blocks_per_row + blk];
                (unpack_f16_lo(sm), unpack_f16_hi(sm))
            }
        } else {
            (0.0f32, 0.0f32)
        };
        let (d1_f, m1_f) = if gm1 < rows_u {
            if compact {
                unpack_q4k_compact_sub(scales_mins, gm1 * compact_sm_row + sb * 5usize, kt)
            } else {
                let sm = scales_mins[gm1 * blocks_per_row + blk];
                (unpack_f16_lo(sm), unpack_f16_hi(sm))
            }
        } else {
            (0.0f32, 0.0f32)
        };
        let (d2_f, m2_f) = if gm2 < rows_u {
            if compact {
                unpack_q4k_compact_sub(scales_mins, gm2 * compact_sm_row + sb * 5usize, kt)
            } else {
                let sm = scales_mins[gm2 * blocks_per_row + blk];
                (unpack_f16_lo(sm), unpack_f16_hi(sm))
            }
        } else {
            (0.0f32, 0.0f32)
        };
        let (d3_f, m3_f) = if gm3 < rows_u {
            if compact {
                unpack_q4k_compact_sub(scales_mins, gm3 * compact_sm_row + sb * 5usize, kt)
            } else {
                let sm = scales_mins[gm3 * blocks_per_row + blk];
                (unpack_f16_lo(sm), unpack_f16_hi(sm))
            }
        } else {
            (0.0f32, 0.0f32)
        };
        let d_vec = pack_f16_vec4(
            f16::cast_from(d0_f),
            f16::cast_from(d1_f),
            f16::cast_from(d2_f),
            f16::cast_from(d3_f),
        );
        let m_vec = pack_f16_vec4(
            f16::cast_from(m0_f),
            f16::cast_from(m1_f),
            f16::cast_from(m2_f),
            f16::cast_from(m3_f),
        );
        let _ = zero_h;

        #[unroll]
        for sub in 0..2usize {
            let q_off = sb * 32usize + chunk * 8usize + kc * 2usize + sub;
            let q0 = if gm0 < rows_u {
                qs[gm0 * qs_stride + q_off]
            } else {
                0u32
            };
            let q1 = if gm1 < rows_u {
                qs[gm1 * qs_stride + q_off]
            } else {
                0u32
            };
            let q2 = if gm2 < rows_u {
                qs[gm2 * qs_stride + q_off]
            } else {
                0u32
            };
            let q3 = if gm3 < rows_u {
                qs[gm3 * qs_stride + q_off]
            } else {
                0u32
            };
            #[unroll]
            for byte_i in 0..4usize {
                let sh = (byte_i * 8usize) as u32;
                let b0 = (q0 >> sh) & 0xFFu32;
                let b1 = (q1 >> sh) & 0xFFu32;
                let b2 = (q2 >> sh) & 0xFFu32;
                let b3 = (q3 >> sh) & 0xFFu32;
                let n0 = select(use_hi, b0 >> 4u32, b0 & 0x0Fu32);
                let n1 = select(use_hi, b1 >> 4u32, b1 & 0x0Fu32);
                let n2 = select(use_hi, b2 >> 4u32, b2 & 0x0Fu32);
                let n3 = select(use_hi, b3 >> 4u32, b3 & 0x0Fu32);
                let vq = pack_f16_vec4(
                    f16::cast_from(n0),
                    f16::cast_from(n1),
                    f16::cast_from(n2),
                    f16::cast_from(n3),
                );
                buf_w[(k_base + sub * 4usize + byte_i) * 16usize + mg] = vq * d_vec - m_vec;
            }
        }
        sync_cube();

        let mut k = 0usize;
        while k < BLK64_K {
            #[unroll]
            for dk in 0..4usize {
                let kk = k + dk;
                let w0 = unpack_f16_vec4(buf_w[kk * 16usize + mg0]);
                let w1 = unpack_f16_vec4(buf_w[kk * 16usize + mg1]);
                let x0 = buf_x[kk * 16usize + bg0];
                let x1 = buf_x[kk * 16usize + bg1];

                let xv0 = Vector::new(f32::cast_from(x0.extract(0usize)));
                let xv1 = Vector::new(f32::cast_from(x0.extract(1usize)));
                let xv2 = Vector::new(f32::cast_from(x0.extract(2usize)));
                let xv3 = Vector::new(f32::cast_from(x0.extract(3usize)));
                let xv4 = Vector::new(f32::cast_from(x1.extract(0usize)));
                let xv5 = Vector::new(f32::cast_from(x1.extract(1usize)));
                let xv6 = Vector::new(f32::cast_from(x1.extract(2usize)));
                let xv7 = Vector::new(f32::cast_from(x1.extract(3usize)));

                c00 = fma(w0, xv0, c00);
                c01 = fma(w0, xv1, c01);
                c02 = fma(w0, xv2, c02);
                c03 = fma(w0, xv3, c03);
                c04 = fma(w0, xv4, c04);
                c05 = fma(w0, xv5, c05);
                c06 = fma(w0, xv6, c06);
                c07 = fma(w0, xv7, c07);

                c10 = fma(w1, xv0, c10);
                c11 = fma(w1, xv1, c11);
                c12 = fma(w1, xv2, c12);
                c13 = fma(w1, xv3, c13);
                c14 = fma(w1, xv4, c14);
                c15 = fma(w1, xv5, c15);
                c16 = fma(w1, xv6, c16);
                c17 = fma(w1, xv7, c17);
            }
            k += 4usize;
        }
        sync_cube();
    }

    let m_out0 = m_base + mg0 * 4usize;
    let m_out1 = m_base + mg1 * 4usize;
    let b_out0 = b_base + bg0 * 4usize;
    let b_out1 = b_base + bg1 * 4usize;
    store_tile_64x64_f32(
        out, b_out0, m_out0, batch_u, rows_u, c00, c01, c02, c03, c04, c05, c06, c07,
    );
    store_tile_64x64_f32(
        out, b_out0, m_out1, batch_u, rows_u, c10, c11, c12, c13, c14, c15, c16, c17,
    );
    let _ = b_out1;
}
/// Single-wave (`CubeDim = 64`) native `f16` `64x64x32` (`TM=8, TN=8`) GEMM for `F16Packed`.
#[cube(launch_unchecked)]
pub(crate) fn gemm_64x64_f16_packed_kernel(
    w: &[Vector<f16, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let m_base = (CUBE_POS_X as usize) * BLK64_N;
    let b_base = (CUBE_POS_Y as usize) * BLK64_M;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let vec4_cols = cols_u / 4usize;
    let blocks_per_row = cols_u / 32usize;

    let mut buf_w = Shared::<[Vector<f16, Const<4>>]>::new_slice(512usize);
    let mut buf_x = Shared::<[Vector<f16, Const<4>>]>::new_slice(512usize);

    let mut c00 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c01 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c02 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c03 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c04 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c05 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c06 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c07 = Vector::<f32, Const<4>>::new(0.0f32);

    let mut c10 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c11 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c12 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c13 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c14 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c15 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c16 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c17 = Vector::<f32, Const<4>>::new(0.0f32);

    let mg = tid / 4usize;
    let kc = tid % 4usize;
    let gm0 = m_base + mg * 4usize;
    let gm1 = gm0 + 1usize;
    let gm2 = gm0 + 2usize;
    let gm3 = gm0 + 3usize;
    let sh_k_base = kc * 8usize;

    let th_r = tid % 8usize;
    let th_c = tid / 8usize;
    let mg0 = th_r * 2usize;
    let mg1 = mg0 + 1usize;
    let bg0 = th_c * 2usize;
    let zero_wv = Vector::<f16, Const<4>>::new(f16::new(0.0));

    for blk in 0..blocks_per_row {
        load_x_tile_64x32_f16(x, &mut buf_x, blk, b_base, batch_u, vec4_cols, tid);
        let kv_base = blk * 8usize + kc * 2usize;
        #[unroll]
        for sub in 0..2usize {
            let kv = kv_base + sub;
            let w0 = if gm0 < rows_u {
                w[gm0 * vec4_cols + kv]
            } else {
                zero_wv
            };
            let w1 = if gm1 < rows_u {
                w[gm1 * vec4_cols + kv]
            } else {
                zero_wv
            };
            let w2 = if gm2 < rows_u {
                w[gm2 * vec4_cols + kv]
            } else {
                zero_wv
            };
            let w3 = if gm3 < rows_u {
                w[gm3 * vec4_cols + kv]
            } else {
                zero_wv
            };
            #[unroll]
            for j in 0..4usize {
                let kk = sh_k_base + sub * 4usize + j;
                buf_w[kk * 16usize + mg] =
                    pack_f16_vec4(w0.extract(j), w1.extract(j), w2.extract(j), w3.extract(j));
            }
        }
        sync_cube();

        let mut k = 0usize;
        while k < BLK64_K {
            #[unroll]
            for dk in 0..4usize {
                let kk = k + dk;
                let w0 = unpack_f16_vec4(buf_w[kk * 16usize + mg0]);
                let w1 = unpack_f16_vec4(buf_w[kk * 16usize + mg1]);
                let x0 = buf_x[kk * 16usize + bg0];
                let x1 = buf_x[kk * 16usize + bg0 + 1usize];

                let xv0 = Vector::new(f32::cast_from(x0.extract(0usize)));
                let xv1 = Vector::new(f32::cast_from(x0.extract(1usize)));
                let xv2 = Vector::new(f32::cast_from(x0.extract(2usize)));
                let xv3 = Vector::new(f32::cast_from(x0.extract(3usize)));
                let xv4 = Vector::new(f32::cast_from(x1.extract(0usize)));
                let xv5 = Vector::new(f32::cast_from(x1.extract(1usize)));
                let xv6 = Vector::new(f32::cast_from(x1.extract(2usize)));
                let xv7 = Vector::new(f32::cast_from(x1.extract(3usize)));

                c00 = fma(w0, xv0, c00);
                c01 = fma(w0, xv1, c01);
                c02 = fma(w0, xv2, c02);
                c03 = fma(w0, xv3, c03);
                c04 = fma(w0, xv4, c04);
                c05 = fma(w0, xv5, c05);
                c06 = fma(w0, xv6, c06);
                c07 = fma(w0, xv7, c07);

                c10 = fma(w1, xv0, c10);
                c11 = fma(w1, xv1, c11);
                c12 = fma(w1, xv2, c12);
                c13 = fma(w1, xv3, c13);
                c14 = fma(w1, xv4, c14);
                c15 = fma(w1, xv5, c15);
                c16 = fma(w1, xv6, c16);
                c17 = fma(w1, xv7, c17);
            }
            k += 4usize;
        }
        sync_cube();
    }

    let m_out0 = m_base + mg0 * 4usize;
    let m_out1 = m_base + mg1 * 4usize;
    let b_out0 = b_base + bg0 * 4usize;
    store_tile_64x64_f32(
        out, b_out0, m_out0, batch_u, rows_u, c00, c01, c02, c03, c04, c05, c06, c07,
    );
    store_tile_64x64_f32(
        out, b_out0, m_out1, batch_u, rows_u, c10, c11, c12, c13, c14, c15, c16, c17,
    );
}
/// Shared-memory tiled F16 prefill GEMM (`w_packed` packs 2 f16 weights per `u32`).
#[cube(launch_unchecked)]
pub(crate) fn gemm_f16_packed_kernel(
    w_packed: &[u32],
    x: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let lx = UNIT_POS_X as usize;
    let ly = UNIT_POS_Y as usize;
    let b = (CUBE_POS_Y as usize) * TILE_M + ly;
    let m = (CUBE_POS_X as usize) * TILE_N + lx;
    let cols_u = cols as usize;
    let words_per_row = cols_u / 2usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;

    let mut tile_x = Shared::<[f32]>::new_slice(TILE_M * TILE_K);
    let mut tile_w = Shared::<[f32]>::new_slice(TILE_N * TILE_K);

    let mut acc = 0.0f32;
    let n_tiles = cols_u.div_ceil(TILE_K);
    for t in 0..n_tiles {
        let k_x = t * TILE_K + lx;
        let k_w = t * TILE_K + ly;
        tile_x[ly * TILE_K + lx] = if b < batch_u && k_x < cols_u {
            x[b * cols_u + k_x]
        } else {
            0.0f32
        };
        tile_w[lx * TILE_K + ly] = if m < rows_u && k_w < cols_u {
            let word = w_packed[m * words_per_row + k_w / 2usize];
            select(
                (k_w % 2usize) == 0usize,
                unpack_f16_lo(word),
                unpack_f16_hi(word),
            )
        } else {
            0.0f32
        };
        sync_cube();

        #[unroll]
        for k in 0..TILE_K {
            acc += tile_x[ly * TILE_K + k] * tile_w[lx * TILE_K + k];
        }
        sync_cube();
    }

    if b < batch_u && m < rows_u {
        out[b * rows_u + m] = acc;
    }
}
/// Shared-memory tiled BF16 prefill GEMM fallback when `cols` is not a multiple of 32.
#[cube(launch_unchecked)]
pub(crate) fn gemm_bf16_packed_kernel(
    w_packed: &[u32],
    x: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let lx = UNIT_POS_X as usize;
    let ly = UNIT_POS_Y as usize;
    let b = (CUBE_POS_Y as usize) * TILE_M + ly;
    let m = (CUBE_POS_X as usize) * TILE_N + lx;
    let cols_u = cols as usize;
    let words_per_row = cols_u / 2usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;

    let mut tile_x = Shared::<[f32]>::new_slice(TILE_M * TILE_K);
    let mut tile_w = Shared::<[f32]>::new_slice(TILE_N * TILE_K);

    let mut acc = 0.0f32;
    let n_tiles = cols_u.div_ceil(TILE_K);
    for t in 0..n_tiles {
        let k_x = t * TILE_K + lx;
        let k_w = t * TILE_K + ly;
        tile_x[ly * TILE_K + lx] = if b < batch_u && k_x < cols_u {
            x[b * cols_u + k_x]
        } else {
            0.0f32
        };
        tile_w[lx * TILE_K + ly] = if m < rows_u && k_w < cols_u {
            let word = w_packed[m * words_per_row + k_w / 2usize];
            select(
                (k_w % 2usize) == 0usize,
                crate::kernels::fp16_util::unpack_bf16_lo(word),
                crate::kernels::fp16_util::unpack_bf16_hi(word),
            )
        } else {
            0.0f32
        };
        sync_cube();

        #[unroll]
        for k in 0..TILE_K {
            acc += tile_x[ly * TILE_K + k] * tile_w[lx * TILE_K + k];
        }
        sync_cube();
    }

    if b < batch_u && m < rows_u {
        out[b * rows_u + m] = acc;
    }
}
