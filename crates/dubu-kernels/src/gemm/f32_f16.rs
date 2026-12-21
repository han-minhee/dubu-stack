#[allow(unused_imports)]
use super::cmma_i8::*;
#[allow(unused_imports)]
use super::cmma8_metal::*;
#[allow(unused_imports)]
use super::kquants::*;
#[allow(unused_imports)]
use super::tile_helpers::*;
#[allow(unused_imports)]
use super::wmma_q8::*;

use crate::backend::{GpuBuffer, UmaDevice};
use crate::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

#[allow(unused_imports)]
use super::*;

/// Single-wave (`CubeDim = 64`) native `f16` `64x64x32` (`TM=8, TN=8`) GEMM for `Q4_0 SoA` (`is_q4=true`) and `Q8_0 SoA` (`is_q4=false`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_64x64_q_f16_kernel(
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
    let eight_v = Vector::<f16, Const<4>>::new(f16::new(8.0f32));
    let zero_h = f16::new(0.0f32);
    let h256 = f16::new(256.0f32);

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
pub(super) fn unpack_f16_vec4(v: Vector<f16, Const<4>>) -> Vector<f32, Const<4>> {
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
pub(super) fn gemm_64x64_q4k_f16_kernel(
    qs: &[u32],
    scales_mins: &[f16],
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
    let sb_per_row = cols_u / 256usize;
    let blocks_per_row = cols_u / 32usize;
    let qs_stride = sb_per_row * 32usize;
    let spr_f16 = sb_per_row * 16usize;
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
    let zero_h = f16::new(0.0f32);
    let k_base = kc * 8usize;

    for blk in 0..blocks_per_row {
        load_x_tile_64x32_f16(x, &mut buf_x, blk, b_base, batch_u, vec4_cols, tid);

        let sb = blk / 8usize;
        let kt = blk % 8usize;
        let chunk = kt / 2usize;
        let use_hi = (kt % 2usize) != 0usize;
        let sm_off = blk * 2usize;

        let d0 = if gm0 < rows_u {
            scales_mins[gm0 * spr_f16 + sm_off]
        } else {
            zero_h
        };
        let m0 = if gm0 < rows_u {
            scales_mins[gm0 * spr_f16 + sm_off + 1usize]
        } else {
            zero_h
        };
        let d1 = if gm1 < rows_u {
            scales_mins[gm1 * spr_f16 + sm_off]
        } else {
            zero_h
        };
        let m1 = if gm1 < rows_u {
            scales_mins[gm1 * spr_f16 + sm_off + 1usize]
        } else {
            zero_h
        };
        let d2 = if gm2 < rows_u {
            scales_mins[gm2 * spr_f16 + sm_off]
        } else {
            zero_h
        };
        let m2 = if gm2 < rows_u {
            scales_mins[gm2 * spr_f16 + sm_off + 1usize]
        } else {
            zero_h
        };
        let d3 = if gm3 < rows_u {
            scales_mins[gm3 * spr_f16 + sm_off]
        } else {
            zero_h
        };
        let m3 = if gm3 < rows_u {
            scales_mins[gm3 * spr_f16 + sm_off + 1usize]
        } else {
            zero_h
        };
        let d_vec = pack_f16_vec4(d0, d1, d2, d3);
        let m_vec = pack_f16_vec4(m0, m1, m2, m3);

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
pub(super) fn gemm_64x64_f16_packed_kernel(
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
    let zero_wv = Vector::<f16, Const<4>>::new(f16::new(0.0f32));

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

/// Shared-memory tiled F32 prefill GEMM: `out[b, m] = sum_k x[b, k] * w[m, k]`.
#[cube(launch_unchecked)]
pub(super) fn gemm_f32_kernel(
    w: &[f32],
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
            w[m * cols_u + k_w]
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

/// Single-wave (`CubeDim = 64`) vectorized FP32 `64x64x16` (`TM=8, TN=8`) prefill GEMM.
/// Requires `cols % 16 == 0` and 16-byte aligned `w`/`x` buffers.
#[cube(launch_unchecked)]
pub(super) fn gemm_64x64_f32_vec4_kernel(
    w: &[Vector<f32, Const<4>>],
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
    let n_k_blks = cols_u / 16usize;

    let mut buf_w = Shared::<[Vector<f32, Const<4>>]>::new_slice(256usize);
    let mut buf_x = Shared::<[Vector<f32, Const<4>>]>::new_slice(256usize);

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
    let gb0 = b_base + mg * 4usize;
    let gb1 = gb0 + 1usize;
    let gb2 = gb0 + 2usize;
    let gb3 = gb0 + 3usize;
    let sh_k_base = kc * 4usize;

    let th_r = tid % 8usize;
    let th_c = tid / 8usize;
    let mg0 = th_r * 2usize;
    let mg1 = mg0 + 1usize;
    let bg0 = th_c * 2usize;
    let bg1 = bg0 + 1usize;
    let zero_v = Vector::<f32, Const<4>>::new(0.0f32);

    for blk in 0..n_k_blks {
        let kv = blk * 4usize + kc;
        let x0 = if gb0 < batch_u {
            x[gb0 * vec4_cols + kv]
        } else {
            zero_v
        };
        let x1 = if gb1 < batch_u {
            x[gb1 * vec4_cols + kv]
        } else {
            zero_v
        };
        let x2 = if gb2 < batch_u {
            x[gb2 * vec4_cols + kv]
        } else {
            zero_v
        };
        let x3 = if gb3 < batch_u {
            x[gb3 * vec4_cols + kv]
        } else {
            zero_v
        };
        let w0 = if gm0 < rows_u {
            w[gm0 * vec4_cols + kv]
        } else {
            zero_v
        };
        let w1 = if gm1 < rows_u {
            w[gm1 * vec4_cols + kv]
        } else {
            zero_v
        };
        let w2 = if gm2 < rows_u {
            w[gm2 * vec4_cols + kv]
        } else {
            zero_v
        };
        let w3 = if gm3 < rows_u {
            w[gm3 * vec4_cols + kv]
        } else {
            zero_v
        };
        #[unroll]
        for j in 0..4usize {
            let kk = sh_k_base + j;
            buf_x[kk * 16usize + mg] =
                pack_f32_vec4(x0.extract(j), x1.extract(j), x2.extract(j), x3.extract(j));
            buf_w[kk * 16usize + mg] =
                pack_f32_vec4(w0.extract(j), w1.extract(j), w2.extract(j), w3.extract(j));
        }
        sync_cube();

        #[unroll]
        for kk in 0..16usize {
            let tw0 = buf_w[kk * 16usize + mg0];
            let tw1 = buf_w[kk * 16usize + mg1];
            let tx0 = buf_x[kk * 16usize + bg0];
            let tx1 = buf_x[kk * 16usize + bg1];

            let xv0 = Vector::new(tx0.extract(0usize));
            let xv1 = Vector::new(tx0.extract(1usize));
            let xv2 = Vector::new(tx0.extract(2usize));
            let xv3 = Vector::new(tx0.extract(3usize));
            let xv4 = Vector::new(tx1.extract(0usize));
            let xv5 = Vector::new(tx1.extract(1usize));
            let xv6 = Vector::new(tx1.extract(2usize));
            let xv7 = Vector::new(tx1.extract(3usize));

            c00 = fma(tw0, xv0, c00);
            c01 = fma(tw0, xv1, c01);
            c02 = fma(tw0, xv2, c02);
            c03 = fma(tw0, xv3, c03);
            c04 = fma(tw0, xv4, c04);
            c05 = fma(tw0, xv5, c05);
            c06 = fma(tw0, xv6, c06);
            c07 = fma(tw0, xv7, c07);

            c10 = fma(tw1, xv0, c10);
            c11 = fma(tw1, xv1, c11);
            c12 = fma(tw1, xv2, c12);
            c13 = fma(tw1, xv3, c13);
            c14 = fma(tw1, xv4, c14);
            c15 = fma(tw1, xv5, c15);
            c16 = fma(tw1, xv6, c16);
            c17 = fma(tw1, xv7, c17);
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

/// Single-wave (`CubeDim = 64`) vectorized FP32 `32x32x16` (`TM=4, TN=4`, 4 KiB LDS) prefill GEMM
/// for high CU occupancy on medium-N projections (e.g. MoE router `[256, 2048]`).
#[cube(launch_unchecked)]
pub(super) fn gemm_32x32_f32_vec4_kernel(
    w: &[Vector<f32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let m_base = (CUBE_POS_X as usize) * 32usize;
    let b_base = (CUBE_POS_Y as usize) * 32usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let vec4_cols = cols_u / 4usize;
    let n_k_blks = cols_u / 16usize;

    let mut buf_w = Shared::<[Vector<f32, Const<4>>]>::new_slice(128usize);
    let mut buf_x = Shared::<[Vector<f32, Const<4>>]>::new_slice(128usize);

    let mut c0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c3 = Vector::<f32, Const<4>>::new(0.0f32);

    let is_x = tid >= 32usize;
    let tg = (tid % 32usize) / 4usize;
    let kc = tid % 4usize;
    let sh_k_base = kc * 4usize;
    let row_base = select(is_x, b_base, m_base) + tg * 4usize;
    let row_limit = select(is_x, batch_u, rows_u);

    let th_r = tid % 8usize;
    let th_c = tid / 8usize;
    let zero_v = Vector::<f32, Const<4>>::new(0.0f32);

    for blk in 0..n_k_blks {
        let kv = blk * 4usize + kc;
        let r0 = row_base;
        let r1 = r0 + 1usize;
        let r2 = r0 + 2usize;
        let r3 = r0 + 3usize;
        let v0 = if r0 < row_limit {
            if is_x {
                x[r0 * vec4_cols + kv]
            } else {
                w[r0 * vec4_cols + kv]
            }
        } else {
            zero_v
        };
        let v1 = if r1 < row_limit {
            if is_x {
                x[r1 * vec4_cols + kv]
            } else {
                w[r1 * vec4_cols + kv]
            }
        } else {
            zero_v
        };
        let v2 = if r2 < row_limit {
            if is_x {
                x[r2 * vec4_cols + kv]
            } else {
                w[r2 * vec4_cols + kv]
            }
        } else {
            zero_v
        };
        let v3 = if r3 < row_limit {
            if is_x {
                x[r3 * vec4_cols + kv]
            } else {
                w[r3 * vec4_cols + kv]
            }
        } else {
            zero_v
        };
        #[unroll]
        for j in 0..4usize {
            let kk = sh_k_base + j;
            let packed = pack_f32_vec4(v0.extract(j), v1.extract(j), v2.extract(j), v3.extract(j));
            if is_x {
                buf_x[kk * 8usize + tg] = packed;
            } else {
                buf_w[kk * 8usize + tg] = packed;
            }
        }
        sync_cube();

        #[unroll]
        for kk in 0..16usize {
            let tw = buf_w[kk * 8usize + th_r];
            let tx = buf_x[kk * 8usize + th_c];
            c0 = fma(tw, Vector::new(tx.extract(0usize)), c0);
            c1 = fma(tw, Vector::new(tx.extract(1usize)), c1);
            c2 = fma(tw, Vector::new(tx.extract(2usize)), c2);
            c3 = fma(tw, Vector::new(tx.extract(3usize)), c3);
        }
        sync_cube();
    }

    let gm = m_base + th_r * 4usize;
    let gb = b_base + th_c * 4usize;
    store_col4_f32(out, gb, gm, batch_u, rows_u, c0);
    store_col4_f32(out, gb + 1usize, gm, batch_u, rows_u, c1);
    store_col4_f32(out, gb + 2usize, gm, batch_u, rows_u, c2);
    store_col4_f32(out, gb + 3usize, gm, batch_u, rows_u, c3);
}

/// Shared-memory tiled F16 prefill GEMM (`w_packed` packs 2 f16 weights per `u32`).
#[cube(launch_unchecked)]
pub(super) fn gemm_f16_packed_kernel(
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
pub(super) fn gemm_bf16_packed_kernel(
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
                crate::fp16_util::unpack_bf16_lo(word),
                crate::fp16_util::unpack_bf16_hi(word),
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

/// Cooperative 128-thread `64x64x32` (`TM=4, TN=8`, `16 KiB` SMEM, explicit `fma()`)
/// prefill GEMM compiled at comptime for `weight_kind`: `0 = F16Packed`, `1 = Q8_0 SoA`, `2 = Q4_0 SoA`, `3 = BF16Packed`.
/// All 128 threads cooperate on both `W` and `X` tile loads with zero wave divergence.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_64x64_kernel(
    w_or_qs: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] weight_kind: u32,
) {
    let tid = UNIT_POS_X as usize;
    let m_base = (CUBE_POS_X as usize) * BLK64_N;
    let b_base = (CUBE_POS_Y as usize) * BLK64_M;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let spr_u = scales_per_row_u32 as usize;
    let vec4_cols = cols_u / 4usize;
    let words_per_row = select(
        weight_kind == 1u32,
        qs_row_stride_u32 as usize,
        cols_u / 2usize,
    );
    let blocks_per_row = cols_u / 32usize;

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

    for blk in 0..blocks_per_row {
        if tid < 64usize {
            load_w_tile_vec4_f32(
                w_or_qs,
                scales,
                &mut buf_w,
                blk,
                m_base,
                rows_u,
                words_per_row,
                blocks_per_row,
                spr_u,
                16usize,
                tid,
                weight_kind,
            );
        } else {
            load_x_tile_64x32_f32_vec4(
                x,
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
        while k < BLK64_K {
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
        m_base + th_r * 4usize,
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

/// Single-wave (`CubeDim = 64`) `32x64x32` (`TM=4, TN=8`) prefill GEMM with zero cross-wave sync stalls
/// and `12 KiB` LDS (2 waves/SP) for narrow output matrices (`rows <= 1536`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_32x64_kernel(
    w_or_qs: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] weight_kind: u32,
) {
    let tid = UNIT_POS_X as usize;
    let m_base = (CUBE_POS_X as usize) * 32usize;
    let b_base = (CUBE_POS_Y as usize) * BLK64_M;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let spr_u = scales_per_row_u32 as usize;
    let vec4_cols = cols_u / 4usize;
    let words_per_row = select(
        weight_kind == 1u32,
        qs_row_stride_u32 as usize,
        cols_u / 2usize,
    );
    let blocks_per_row = cols_u / 32usize;

    let mut buf_w = Shared::<[Vector<f32, Const<4>>]>::new_slice(256usize);
    let mut buf_x = Shared::<[Vector<f32, Const<4>>]>::new_slice(512usize);

    let mut c0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c4 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c5 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c6 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c7 = Vector::<f32, Const<4>>::new(0.0f32);

    let th_r = tid % 8usize;
    let th_c = tid / 8usize;
    let bg0 = th_c * 2usize;
    let bg1 = bg0 + 1usize;

    for blk in 0..blocks_per_row {
        load_x_tile_64x32_f32_vec4(x, &mut buf_x, blk, b_base, batch_u, vec4_cols, tid);
        if tid < 32usize {
            load_w_tile_vec4_f32(
                w_or_qs,
                scales,
                &mut buf_w,
                blk,
                m_base,
                rows_u,
                words_per_row,
                blocks_per_row,
                spr_u,
                8usize,
                tid,
                weight_kind,
            );
        }
        sync_cube();

        let mut k = 0usize;
        while k < BLK64_K {
            #[unroll]
            for dk in 0..4usize {
                let kk = k + dk;
                let wv = buf_w[kk * 8usize + th_r];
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
        m_base + th_r * 4usize,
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

/// Block-coalesced 32x32x32 register-tiled (`2x2` per thread) UMA-SoA `Q8_0` prefill GEMM.
/// Loads contiguous `x` along K (`32` consecutive `f32`s) and contiguous `qs` words (`8` words/row),
/// decoding `scales` once per 32-element block and reusing each dequantized weight across `32` tokens.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q8_0_soa_kernel(
    qs: &[u32],
    scales: &[u32],
    x: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
) {
    let lx = UNIT_POS_X as usize;
    let ly = UNIT_POS_Y as usize;
    let tid = ly * 16usize + lx;
    let m_base = (CUBE_POS_X as usize) * BLK_N;
    let b_base = (CUBE_POS_Y as usize) * BLK_M;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let qs_stride = qs_row_stride_u32 as usize;
    let spr_u = scales_per_row_u32 as usize;
    let blocks_per_row = cols_u / 32usize;

    let mut tile_x = Shared::<[f32]>::new_slice(BLK_M * BLK_STRIDE);
    let mut tile_w = Shared::<[f32]>::new_slice(BLK_N * BLK_STRIDE);

    let mut acc00 = 0.0f32;
    let mut acc01 = 0.0f32;
    let mut acc10 = 0.0f32;
    let mut acc11 = 0.0f32;

    let x_row0 = tid / 32usize;
    let x_col = tid % 32usize;
    let w_row = tid / 8usize;
    let w_word = tid % 8usize;
    let gm = m_base + w_row;
    let gm_valid = gm < rows_u;
    let sh_w_base = w_row * BLK_STRIDE + w_word * 4usize;

    for blk in 0..blocks_per_row {
        let k_x = blk * 32usize + x_col;
        #[unroll]
        for r in 0..4usize {
            let xr = x_row0 + r * 8usize;
            let gb = b_base + xr;
            tile_x[xr * BLK_STRIDE + x_col] = if gb < batch_u {
                x[gb * cols_u + k_x]
            } else {
                0.0f32
            };
        }

        if gm_valid {
            let s_word = scales[gm * spr_u + blk / 2usize];
            let d = select(
                (blk % 2usize) == 0usize,
                unpack_f16_lo(s_word),
                unpack_f16_hi(s_word),
            );
            let q_word = qs[gm * qs_stride + blk * 8usize + w_word];
            tile_w[sh_w_base] = d * sign_extend_i8(q_word);
            tile_w[sh_w_base + 1usize] = d * sign_extend_i8(q_word >> 8u32);
            tile_w[sh_w_base + 2usize] = d * sign_extend_i8(q_word >> 16u32);
            tile_w[sh_w_base + 3usize] = d * sign_extend_i8(q_word >> 24u32);
        } else {
            tile_w[sh_w_base] = 0.0f32;
            tile_w[sh_w_base + 1usize] = 0.0f32;
            tile_w[sh_w_base + 2usize] = 0.0f32;
            tile_w[sh_w_base + 3usize] = 0.0f32;
        }
        sync_cube();

        let bx0 = ly * BLK_STRIDE;
        let bx1 = (ly + 16usize) * BLK_STRIDE;
        let bm0 = lx * BLK_STRIDE;
        let bm1 = (lx + 16usize) * BLK_STRIDE;
        let mut k = 0usize;
        while k < BLK_K {
            #[unroll]
            for dk in 0..4usize {
                let kk = k + dk;
                let xv0 = tile_x[bx0 + kk];
                let xv1 = tile_x[bx1 + kk];
                let wv0 = tile_w[bm0 + kk];
                let wv1 = tile_w[bm1 + kk];
                acc00 += xv0 * wv0;
                acc01 += xv0 * wv1;
                acc10 += xv1 * wv0;
                acc11 += xv1 * wv1;
            }
            k += 4usize;
        }
        sync_cube();
    }

    let b0 = b_base + ly;
    let b1 = b0 + 16usize;
    let m0 = m_base + lx;
    let m1 = m0 + 16usize;
    if b0 < batch_u {
        if m0 < rows_u {
            out[b0 * rows_u + m0] = acc00;
        }
        if m1 < rows_u {
            out[b0 * rows_u + m1] = acc01;
        }
    }
    if b1 < batch_u {
        if m0 < rows_u {
            out[b1 * rows_u + m0] = acc10;
        }
        if m1 < rows_u {
            out[b1 * rows_u + m1] = acc11;
        }
    }
}

/// Block-coalesced 32x32x32 register-tiled (`2x2` per thread) UMA-SoA `Q4_0` prefill GEMM.
/// Loads contiguous `x` along K (`32` consecutive `f32`s) and contiguous `qs` words (`4` words/row),
/// decoding `scales` once per 32-element block and reusing each dequantized weight across `32` tokens.
#[cube(launch_unchecked)]
pub(super) fn gemm_q4_0_soa_kernel(
    qs: &[u32],
    scales: &[u32],
    x: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    scales_per_row_u32: u32,
) {
    let lx = UNIT_POS_X as usize;
    let ly = UNIT_POS_Y as usize;
    let tid = ly * 16usize + lx;
    let m_base = (CUBE_POS_X as usize) * BLK_N;
    let b_base = (CUBE_POS_Y as usize) * BLK_M;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let spr_u = scales_per_row_u32 as usize;
    let blocks_per_row = cols_u / 32usize;

    let mut tile_x = Shared::<[f32]>::new_slice(BLK_M * BLK_STRIDE);
    let mut tile_w = Shared::<[f32]>::new_slice(BLK_N * BLK_STRIDE);

    let mut acc00 = 0.0f32;
    let mut acc01 = 0.0f32;
    let mut acc10 = 0.0f32;
    let mut acc11 = 0.0f32;

    let x_row0 = tid / 32usize;
    let x_col = tid % 32usize;
    let w_row = tid / 4usize;
    let w_word = tid % 4usize;
    let gm = m_base + w_row;
    let sh_w_base = w_row * BLK_STRIDE + w_word * 4usize;

    for blk in 0..blocks_per_row {
        let k_x = blk * 32usize + x_col;
        #[unroll]
        for r in 0..4usize {
            let xr = x_row0 + r * 8usize;
            let gb = b_base + xr;
            tile_x[xr * BLK_STRIDE + x_col] = if gb < batch_u {
                x[gb * cols_u + k_x]
            } else {
                0.0f32
            };
        }

        if tid < 128usize {
            if gm < rows_u {
                let s_word = scales[gm * spr_u + blk / 2usize];
                let d = select(
                    (blk % 2usize) == 0usize,
                    unpack_f16_lo(s_word),
                    unpack_f16_hi(s_word),
                );
                let q_word = qs[gm * blocks_per_row * 4usize + blk * 4usize + w_word];
                #[unroll]
                for byte_i in 0..4usize {
                    let byte = (q_word >> ((byte_i * 8usize) as u32)) & 0xFFu32;
                    tile_w[sh_w_base + byte_i] = d * (f32::cast_from(byte & 0x0Fu32) - 8.0f32);
                    tile_w[sh_w_base + 16usize + byte_i] =
                        d * (f32::cast_from(byte >> 4u32) - 8.0f32);
                }
            } else {
                #[unroll]
                for byte_i in 0..4usize {
                    tile_w[sh_w_base + byte_i] = 0.0f32;
                    tile_w[sh_w_base + 16usize + byte_i] = 0.0f32;
                }
            }
        }
        sync_cube();

        let bx0 = ly * BLK_STRIDE;
        let bx1 = (ly + 16usize) * BLK_STRIDE;
        let bm0 = lx * BLK_STRIDE;
        let bm1 = (lx + 16usize) * BLK_STRIDE;
        let mut k = 0usize;
        while k < BLK_K {
            #[unroll]
            for dk in 0..4usize {
                let kk = k + dk;
                let xv0 = tile_x[bx0 + kk];
                let xv1 = tile_x[bx1 + kk];
                let wv0 = tile_w[bm0 + kk];
                let wv1 = tile_w[bm1 + kk];
                acc00 += xv0 * wv0;
                acc01 += xv0 * wv1;
                acc10 += xv1 * wv0;
                acc11 += xv1 * wv1;
            }
            k += 4usize;
        }
        sync_cube();
    }

    let b0 = b_base + ly;
    let b1 = b0 + 16usize;
    let m0 = m_base + lx;
    let m1 = m0 + 16usize;
    if b0 < batch_u {
        if m0 < rows_u {
            out[b0 * rows_u + m0] = acc00;
        }
        if m1 < rows_u {
            out[b0 * rows_u + m1] = acc01;
        }
    }
    if b1 < batch_u {
        if m0 < rows_u {
            out[b1 * rows_u + m0] = acc10;
        }
        if m1 < rows_u {
            out[b1 * rows_u + m1] = acc11;
        }
    }
}

/// Shared-memory tiled UMA-SoA `Q4_K` prefill GEMM: dequantizes each weight tile once
/// and reuses it across `TILE_M=16` prompt tokens in shared memory.
#[cube(launch_unchecked)]
pub(super) fn gemm_q4k_soa_kernel(
    qs: &[u32],
    scales_mins: &[u32],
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
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let blocks_per_row = cols_u / 256usize;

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
            let blk = k_w / 256usize;
            let in_blk = k_w % 256usize;
            let sub_blk = in_blk / 32usize; // 0..8
            let chunk = sub_blk / 2usize; // 0..4
            let is_hi = sub_blk % 2usize; // 0 => low nibble, 1 => high nibble
            let l = in_blk % 32usize;

            let sm = scales_mins[m * blocks_per_row * 8usize + blk * 8usize + sub_blk];
            let d = unpack_f16_lo(sm);
            let min = unpack_f16_hi(sm);

            let q_byte_idx = chunk * 32usize + l;
            let q_word = qs[m * blocks_per_row * 32usize + blk * 32usize + q_byte_idx / 4usize];
            let byte = (q_word >> (((q_byte_idx % 4usize) * 8usize) as u32)) & 0xFFu32;
            let nib = select(is_hi == 0usize, byte & 0x0Fu32, byte >> 4u32);
            d * f32::cast_from(nib) - min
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

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_gemm_f32_tiled(
    dev: &UmaDevice,
    w_or_qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    weight_kind: u32,
) {
    if rows <= 512 {
        let (count, dim) = gemm_grid_32x64_wave(batch, rows);
        unsafe {
            gemm_32x64_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
                w_or_qs.as_arg(),
                scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                weight_kind,
            );
        }
    } else {
        let count = CubeCount::Static(
            (rows as u32).div_ceil(BLK64_N as u32),
            (batch as u32).div_ceil(BLK64_M as u32),
            1,
        );
        unsafe {
            gemm_64x64_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(128),
                w_or_qs.as_arg(),
                scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                weight_kind,
            );
        }
    }
    dev.record_launch();
}

/// Spill-free single-token **F32** GEMV (`batch == 1`) processing 4 rows/wave with `128-bit` vec4 loads.
#[cube(launch_unchecked)]
pub(super) fn gemv_f32_row4_vec4_kernel(
    w: &[Vector<f32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
) {
    let plane_id = ((CUBE_POS_X as usize) * (CUBE_DIM_X as usize) + (UNIT_POS_X as usize))
        / (PLANE_DIM as usize);
    let row0 = plane_id * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let vec4_cols = (cols as usize) / 4usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r1 = if row0 + 1usize < rows_u {
            row0 + 1usize
        } else {
            row0
        };
        let r2 = if row0 + 2usize < rows_u {
            row0 + 2usize
        } else {
            row0
        };
        let r3 = if row0 + 3usize < rows_u {
            row0 + 3usize
        } else {
            row0
        };
        let o0 = row0 * vec4_cols;
        let o1 = r1 * vec4_cols;
        let o2 = r2 * vec4_cols;
        let o3 = r3 * vec4_cols;

        let mut v = lane;
        while v < vec4_cols {
            let xv = x[v];
            let xf0 = xv.extract(0usize);
            let xf1 = xv.extract(1usize);
            let xf2 = xv.extract(2usize);
            let xf3 = xv.extract(3usize);

            let wv0 = w[o0 + v];
            acc0 += wv0.extract(0usize) * xf0
                + wv0.extract(1usize) * xf1
                + wv0.extract(2usize) * xf2
                + wv0.extract(3usize) * xf3;

            let wv1 = w[o1 + v];
            acc1 += wv1.extract(0usize) * xf0
                + wv1.extract(1usize) * xf1
                + wv1.extract(2usize) * xf2
                + wv1.extract(3usize) * xf3;

            let wv2 = w[o2 + v];
            acc2 += wv2.extract(0usize) * xf0
                + wv2.extract(1usize) * xf1
                + wv2.extract(2usize) * xf2
                + wv2.extract(3usize) * xf3;

            let wv3 = w[o3 + v];
            acc3 += wv3.extract(0usize) * xf0
                + wv3.extract(1usize) * xf1
                + wv3.extract(2usize) * xf2
                + wv3.extract(3usize) * xf3;

            v += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = s0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = s1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = s2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = s3;
        }
    }
}

/// High-occupancy `16x16x128` Split-K4 WMMA (`12,544 B` LDS -> 5 WGs/CU) for small-N wide-K `F32` GEMMs
/// (e.g. MoE router `[128, 6144]`).
#[cube(launch_unchecked)]
pub(super) fn gemm_f32_wmma_tile16_k128_kernel(
    w: &[Vector<f32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let r_base = (CUBE_POS_X as usize) * 16usize;
    let t_base = (CUBE_POS_Y as usize) * 16usize;

    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let n_k128 = cols_u / 128usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 132usize);
    let mut sh_w = Shared::<[f16]>::new_slice(16usize * 132usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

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

    let row_in_pass = tid / 32usize;
    let k_v = tid % 32usize;

    for k128 in 0..n_k128 {
        let k_vec_base = k128 * 32usize + k_v;
        #[unroll]
        for pass in 0..4usize {
            let loc_r = pass * 4usize + row_in_pass;
            let sh_off = loc_r * 132usize + k_v * 4usize;
            let gt = t_base + loc_r;
            if gt < batch_u {
                let xv = x[gt * vec4_cols + k_vec_base];
                #[unroll]
                for c in 0..4usize {
                    sh_x[sh_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_x[sh_off + c] = z;
                }
            }
            let gr = r_base + loc_r;
            if gr < rows_u {
                let wv = w[gr * vec4_cols + k_vec_base];
                #[unroll]
                for c in 0..4usize {
                    sh_w[sh_off + c] = f16::cast_from(wv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_w[sh_off + c] = z;
                }
            }
        }
        sync_cube();

        #[unroll]
        for k_sub in 0..2usize {
            let k_off = p * 32usize + k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 132usize), 132u32);
            cmma::load(&mut b_mat, sh_w.slice(k_off, 16usize * 132usize), 132u32);
            cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
        }
        sync_cube();
    }

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();

    if p == 0usize {
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = t_base + (idx / 16usize);
            let orow = r_base + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[idx]
                    + sh_out[256usize + idx]
                    + sh_out[512usize + idx]
                    + sh_out[768usize + idx];
            }
        }
    }
}

pub fn gemm_f32(
    dev: &UmaDevice,
    w: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    if batch == 1 && cols.is_multiple_of(4) && w.len.is_multiple_of(4) && x.len.is_multiple_of(4) {
        let pdim = dev.profile.plane_dim.max(32);
        let cube_dim = (pdim * 8) as u32;
        let row_quads = rows.div_ceil(4);
        let wgs = row_quads.div_ceil(8).max(1) as u32;
        unsafe {
            gemv_f32_row4_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(wgs, 1, 1),
                CubeDim::new_1d(cube_dim),
                w.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 16
        && rows <= 256
        && cols >= 4096
        && cols.is_multiple_of(128)
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && w.len.is_multiple_of(4)
        && x.len.is_multiple_of(4)
    {
        let grid_x = rows.div_ceil(16) as u32;
        let grid_y = batch.div_ceil(16) as u32;
        unsafe {
            gemm_f32_wmma_tile16_k128_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(128),
                w.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if cols.is_multiple_of(16)
        && w.len.is_multiple_of(4)
        && x.len.is_multiple_of(4)
        && batch >= 16
        && rows >= 16
    {
        let wgs_64 = batch.div_ceil(64) * rows.div_ceil(64);
        if wgs_64 < 64 {
            let (count, dim) = gemm_grid_32x32_wave(batch, rows);
            unsafe {
                gemm_32x32_f32_vec4_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    dim,
                    w.as_vec4_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                );
            }
        } else {
            let (count, dim) = gemm_grid_64x64_wave(batch, rows);
            unsafe {
                gemm_64x64_f32_vec4_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    dim,
                    w.as_vec4_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                );
            }
        }
        dev.record_launch();
        return;
    }
    let (count, dim) = gemm_grid(batch, rows);
    unsafe {
        gemm_f32_kernel::launch_unchecked(
            &dev.client,
            count,
            dim,
            w.as_arg(),
            x.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}

pub fn gemm_f16_packed(
    dev: &UmaDevice,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    if super::wmma_128::try_launch_f16_128x128(dev, w_packed, x, out, batch, rows, cols) {
        return;
    }
    if dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 32 * 1024
        && batch >= 16
        && cols.is_multiple_of(64)
        && x.len.is_multiple_of(4)
        && w_packed.len.is_multiple_of(2)
    {
        let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_f16_packed_wmma_64x128_bk64_w32_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                w_packed.as_f16_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if !dev.supports_cmma_f16_f32
        && dev.supports_cmma8_f16_f32
        && dev.profile.plane_dim == 32
        && batch >= 8
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
        && w_packed.len.is_multiple_of(2)
    {
        let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_f16_packed_cmma8_64x64_metal_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                w_packed.as_f16_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if dev.supports_f16
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
        && w_packed.len.is_multiple_of(2)
    {
        let (count, dim) = gemm_grid_64x64_wave(batch, rows);
        unsafe {
            gemm_64x64_f16_packed_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
                w_packed.as_f16_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if cols.is_multiple_of(32) && x.len.is_multiple_of(4) {
        launch_gemm_f32_tiled(
            dev,
            w_packed,
            w_packed,
            x,
            out,
            batch,
            rows,
            cols,
            cols / 2,
            0,
            0,
        );
        return;
    }
    let (count, dim) = gemm_grid(batch, rows);
    unsafe {
        gemm_f16_packed_kernel::launch_unchecked(
            &dev.client,
            count,
            dim,
            w_packed.as_arg(),
            x.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}

/// Prefill GEMM for `Bf16Packed` weights (`2 bf16` weights packed per `u32`).
pub fn gemm_bf16_packed(
    dev: &UmaDevice,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    if super::wmma_128::try_launch_bf16_128x128(dev, w_packed, x, out, batch, rows, cols) {
        return;
    }
    if dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 32 * 1024
        && batch >= 16
        && cols.is_multiple_of(64)
        && x.len.is_multiple_of(4)
        && w_packed.len.is_multiple_of(4)
    {
        let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_bf16_packed_wmma_64x128_bk64_w32_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                w_packed.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if cols.is_multiple_of(32) && x.len.is_multiple_of(4) {
        launch_gemm_f32_tiled(
            dev,
            w_packed,
            w_packed,
            x,
            out,
            batch,
            rows,
            cols,
            cols / 2,
            0,
            3,
        );
        return;
    }
    let (count, dim) = gemm_grid(batch, rows);
    unsafe {
        gemm_bf16_packed_kernel::launch_unchecked(
            &dev.client,
            count,
            dim,
            w_packed.as_arg(),
            x.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}
