use super::*;

/// Multi-token batched Row-Quad GEMV (`2 <= batch <= 8`) for all 7 canonical `.dubu`
/// UMA Row-Quad formats (`fmt_id = 0..=6`). Loads each weight block once across all
/// `batch` tokens to eliminate the `64x64` prefill tile cliff on small batches.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_rq_batched_b2_8_kernel(
    plane_a: &[Vector<u32, Const<4>>],
    plane_b: &[Vector<u32, Const<4>>],
    scales_a: &[u32],
    scales_b: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    cubes_x: u32,
    #[comptime] fmt_id: u32,
    #[comptime] max_b: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;
    let vec4_cols = (cols as usize) / 4usize;
    let t_base = (CUBE_POS_Z as usize) * comptime!(max_b as usize);
    let rem_b = (batch as usize) - t_base;
    let bc = if rem_b < comptime!(max_b as usize) {
        rem_b
    } else {
        comptime!(max_b as usize)
    };
    let sc_bpr = if comptime!(fmt_id == 6u32) {
        bpr / 2usize
    } else {
        bpr
    };

    let mut a0 = Array::<f32>::new(comptime!(max_b as usize));
    let mut a1 = Array::<f32>::new(comptime!(max_b as usize));
    let mut a2 = Array::<f32>::new(comptime!(max_b as usize));
    let mut a3 = Array::<f32>::new(comptime!(max_b as usize));
    #[unroll]
    for t in 0..comptime!(max_b as usize) {
        a0[t] = 0.0f32;
        a1[t] = 0.0f32;
        a2[t] = 0.0f32;
        a3[t] = 0.0f32;
    }

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < bpr {
            let sc_idx = if comptime!(fmt_id == 6u32) {
                b_idx / 2usize
            } else {
                b_idx
            };
            let sp = scales_a[rq * sc_bpr + sc_idx];
            let s0 = unpack_ue5m3(sp);
            let s1 = unpack_ue5m3(sp >> 8u32);
            let s2 = unpack_ue5m3(sp >> 16u32);
            let s3 = unpack_ue5m3(sp >> 24u32);

            let mut d0 = Array::<f32>::new(comptime!(max_b as usize));
            let mut d1 = Array::<f32>::new(comptime!(max_b as usize));
            let mut d2 = Array::<f32>::new(comptime!(max_b as usize));
            let mut d3 = Array::<f32>::new(comptime!(max_b as usize));
            let mut sx = Array::<f32>::new(comptime!(max_b as usize));
            #[unroll]
            for t in 0..comptime!(max_b as usize) {
                d0[t] = 0.0f32;
                d1[t] = 0.0f32;
                d2[t] = 0.0f32;
                d3[t] = 0.0f32;
                sx[t] = 0.0f32;
            }

            if comptime!(fmt_id == 0u32 || fmt_id == 1u32 || fmt_id == 6u32) {
                // U2_I8 / U3_SLICED / U2_I8_64
                let has_b1 = comptime!(fmt_id == 1u32);
                let bias = if comptime!(fmt_id == 1u32) {
                    3.5f32
                } else {
                    1.5f32
                };
                let mut v1 = Vector::new(0u32);
                if comptime!(has_b1) {
                    v1 = plane_b[rq * bpr + b_idx];
                }
                let m0 = v1.extract(0usize);
                let m1 = v1.extract(1usize);
                let m2 = v1.extract(2usize);
                let m3 = v1.extract(3usize);

                #[unroll]
                for half in 0..2usize {
                    let v2 = plane_a[(rq * bpr + b_idx) * 2usize + half];
                    let w0 = v2.extract(0usize);
                    let w1 = v2.extract(1usize);
                    let w2 = v2.extract(2usize);
                    let w3 = v2.extract(3usize);
                    #[unroll]
                    for k4 in 0..4usize {
                        let sh2 = (k4 * 8usize) as u32;
                        let sh1 = (half * 16usize + k4 * 4usize) as u32;
                        let q0_0 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w0 >> sh2) & 3u32) << 1u32) | ((m0 >> sh1) & 1u32)
                        } else {
                            (w0 >> sh2) & 3u32
                        });
                        let q0_1 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w0 >> (sh2 + 2u32)) & 3u32) << 1u32) | ((m0 >> (sh1 + 1u32)) & 1u32)
                        } else {
                            (w0 >> (sh2 + 2u32)) & 3u32
                        });
                        let q0_2 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w0 >> (sh2 + 4u32)) & 3u32) << 1u32) | ((m0 >> (sh1 + 2u32)) & 1u32)
                        } else {
                            (w0 >> (sh2 + 4u32)) & 3u32
                        });
                        let q0_3 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w0 >> (sh2 + 6u32)) & 3u32) << 1u32) | ((m0 >> (sh1 + 3u32)) & 1u32)
                        } else {
                            (w0 >> (sh2 + 6u32)) & 3u32
                        });

                        let q1_0 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w1 >> sh2) & 3u32) << 1u32) | ((m1 >> sh1) & 1u32)
                        } else {
                            (w1 >> sh2) & 3u32
                        });
                        let q1_1 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w1 >> (sh2 + 2u32)) & 3u32) << 1u32) | ((m1 >> (sh1 + 1u32)) & 1u32)
                        } else {
                            (w1 >> (sh2 + 2u32)) & 3u32
                        });
                        let q1_2 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w1 >> (sh2 + 4u32)) & 3u32) << 1u32) | ((m1 >> (sh1 + 2u32)) & 1u32)
                        } else {
                            (w1 >> (sh2 + 4u32)) & 3u32
                        });
                        let q1_3 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w1 >> (sh2 + 6u32)) & 3u32) << 1u32) | ((m1 >> (sh1 + 3u32)) & 1u32)
                        } else {
                            (w1 >> (sh2 + 6u32)) & 3u32
                        });

                        let q2_0 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w2 >> sh2) & 3u32) << 1u32) | ((m2 >> sh1) & 1u32)
                        } else {
                            (w2 >> sh2) & 3u32
                        });
                        let q2_1 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w2 >> (sh2 + 2u32)) & 3u32) << 1u32) | ((m2 >> (sh1 + 1u32)) & 1u32)
                        } else {
                            (w2 >> (sh2 + 2u32)) & 3u32
                        });
                        let q2_2 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w2 >> (sh2 + 4u32)) & 3u32) << 1u32) | ((m2 >> (sh1 + 2u32)) & 1u32)
                        } else {
                            (w2 >> (sh2 + 4u32)) & 3u32
                        });
                        let q2_3 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w2 >> (sh2 + 6u32)) & 3u32) << 1u32) | ((m2 >> (sh1 + 3u32)) & 1u32)
                        } else {
                            (w2 >> (sh2 + 6u32)) & 3u32
                        });

                        let q3_0 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w3 >> sh2) & 3u32) << 1u32) | ((m3 >> sh1) & 1u32)
                        } else {
                            (w3 >> sh2) & 3u32
                        });
                        let q3_1 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w3 >> (sh2 + 2u32)) & 3u32) << 1u32) | ((m3 >> (sh1 + 1u32)) & 1u32)
                        } else {
                            (w3 >> (sh2 + 2u32)) & 3u32
                        });
                        let q3_2 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w3 >> (sh2 + 4u32)) & 3u32) << 1u32) | ((m3 >> (sh1 + 2u32)) & 1u32)
                        } else {
                            (w3 >> (sh2 + 4u32)) & 3u32
                        });
                        let q3_3 = u32_to_f32_magic(if comptime!(has_b1) {
                            (((w3 >> (sh2 + 6u32)) & 3u32) << 1u32) | ((m3 >> (sh1 + 3u32)) & 1u32)
                        } else {
                            (w3 >> (sh2 + 6u32)) & 3u32
                        });

                        let xb = b_idx * 8usize + half * 4usize + k4;
                        #[unroll]
                        for t in 0..comptime!(max_b as usize) {
                            if t < bc {
                                let xv = x_rot[(t_base + t) * vec4_cols + xb];
                                let xf0 = xv.extract(0usize);
                                let xf1 = xv.extract(1usize);
                                let xf2 = xv.extract(2usize);
                                let xf3 = xv.extract(3usize);
                                sx[t] += xf0 + xf1 + xf2 + xf3;
                                d0[t] = fma(
                                    q0_3,
                                    xf3,
                                    fma(q0_2, xf2, fma(q0_1, xf1, fma(q0_0, xf0, d0[t]))),
                                );
                                d1[t] = fma(
                                    q1_3,
                                    xf3,
                                    fma(q1_2, xf2, fma(q1_1, xf1, fma(q1_0, xf0, d1[t]))),
                                );
                                d2[t] = fma(
                                    q2_3,
                                    xf3,
                                    fma(q2_2, xf2, fma(q2_1, xf1, fma(q2_0, xf0, d2[t]))),
                                );
                                d3[t] = fma(
                                    q3_3,
                                    xf3,
                                    fma(q3_2, xf2, fma(q3_1, xf1, fma(q3_0, xf0, d3[t]))),
                                );
                            }
                        }
                    }
                }
                #[unroll]
                for t in 0..comptime!(max_b as usize) {
                    if t < bc {
                        let bx = bias * sx[t];
                        a0[t] = fma(s0, d0[t] - bx, a0[t]);
                        a1[t] = fma(s1, d1[t] - bx, a1[t]);
                        a2[t] = fma(s2, d2[t] - bx, a2[t]);
                        a3[t] = fma(s3, d3[t] - bx, a3[t]);
                    }
                }
            } else if comptime!(fmt_id == 2u32) {
                // U_RES24: base 2-bit plane_a + residual 2-bit plane_b, separate UE5M3 scales
                let spr = scales_b[rq * bpr + b_idx];
                let sr0 = unpack_ue5m3(spr);
                let sr1 = unpack_ue5m3(spr >> 8u32);
                let sr2 = unpack_ue5m3(spr >> 16u32);
                let sr3 = unpack_ue5m3(spr >> 24u32);
                let mut db0 = Array::<f32>::new(comptime!(max_b as usize));
                let mut db1 = Array::<f32>::new(comptime!(max_b as usize));
                let mut db2 = Array::<f32>::new(comptime!(max_b as usize));
                let mut db3 = Array::<f32>::new(comptime!(max_b as usize));
                #[unroll]
                for t in 0..comptime!(max_b as usize) {
                    db0[t] = 0.0f32;
                    db1[t] = 0.0f32;
                    db2[t] = 0.0f32;
                    db3[t] = 0.0f32;
                }
                #[unroll]
                for half in 0..2usize {
                    let va = plane_a[(rq * bpr + b_idx) * 2usize + half];
                    let vb = plane_b[(rq * bpr + b_idx) * 2usize + half];
                    let wa0 = va.extract(0usize);
                    let wa1 = va.extract(1usize);
                    let wa2 = va.extract(2usize);
                    let wa3 = va.extract(3usize);
                    let wb0 = vb.extract(0usize);
                    let wb1 = vb.extract(1usize);
                    let wb2 = vb.extract(2usize);
                    let wb3 = vb.extract(3usize);
                    #[unroll]
                    for k4 in 0..4usize {
                        let sh = (k4 * 8usize) as u32;
                        let qa0_0 = u32_to_f32_magic((wa0 >> sh) & 3u32);
                        let qa0_1 = u32_to_f32_magic((wa0 >> (sh + 2u32)) & 3u32);
                        let qa0_2 = u32_to_f32_magic((wa0 >> (sh + 4u32)) & 3u32);
                        let qa0_3 = u32_to_f32_magic((wa0 >> (sh + 6u32)) & 3u32);
                        let qa1_0 = u32_to_f32_magic((wa1 >> sh) & 3u32);
                        let qa1_1 = u32_to_f32_magic((wa1 >> (sh + 2u32)) & 3u32);
                        let qa1_2 = u32_to_f32_magic((wa1 >> (sh + 4u32)) & 3u32);
                        let qa1_3 = u32_to_f32_magic((wa1 >> (sh + 6u32)) & 3u32);
                        let qa2_0 = u32_to_f32_magic((wa2 >> sh) & 3u32);
                        let qa2_1 = u32_to_f32_magic((wa2 >> (sh + 2u32)) & 3u32);
                        let qa2_2 = u32_to_f32_magic((wa2 >> (sh + 4u32)) & 3u32);
                        let qa2_3 = u32_to_f32_magic((wa2 >> (sh + 6u32)) & 3u32);
                        let qa3_0 = u32_to_f32_magic((wa3 >> sh) & 3u32);
                        let qa3_1 = u32_to_f32_magic((wa3 >> (sh + 2u32)) & 3u32);
                        let qa3_2 = u32_to_f32_magic((wa3 >> (sh + 4u32)) & 3u32);
                        let qa3_3 = u32_to_f32_magic((wa3 >> (sh + 6u32)) & 3u32);

                        let qb0_0 = u32_to_f32_magic((wb0 >> sh) & 3u32);
                        let qb0_1 = u32_to_f32_magic((wb0 >> (sh + 2u32)) & 3u32);
                        let qb0_2 = u32_to_f32_magic((wb0 >> (sh + 4u32)) & 3u32);
                        let qb0_3 = u32_to_f32_magic((wb0 >> (sh + 6u32)) & 3u32);
                        let qb1_0 = u32_to_f32_magic((wb1 >> sh) & 3u32);
                        let qb1_1 = u32_to_f32_magic((wb1 >> (sh + 2u32)) & 3u32);
                        let qb1_2 = u32_to_f32_magic((wb1 >> (sh + 4u32)) & 3u32);
                        let qb1_3 = u32_to_f32_magic((wb1 >> (sh + 6u32)) & 3u32);
                        let qb2_0 = u32_to_f32_magic((wb2 >> sh) & 3u32);
                        let qb2_1 = u32_to_f32_magic((wb2 >> (sh + 2u32)) & 3u32);
                        let qb2_2 = u32_to_f32_magic((wb2 >> (sh + 4u32)) & 3u32);
                        let qb2_3 = u32_to_f32_magic((wb2 >> (sh + 6u32)) & 3u32);
                        let qb3_0 = u32_to_f32_magic((wb3 >> sh) & 3u32);
                        let qb3_1 = u32_to_f32_magic((wb3 >> (sh + 2u32)) & 3u32);
                        let qb3_2 = u32_to_f32_magic((wb3 >> (sh + 4u32)) & 3u32);
                        let qb3_3 = u32_to_f32_magic((wb3 >> (sh + 6u32)) & 3u32);

                        let xb = b_idx * 8usize + half * 4usize + k4;
                        #[unroll]
                        for t in 0..comptime!(max_b as usize) {
                            if t < bc {
                                let xv = x_rot[(t_base + t) * vec4_cols + xb];
                                let xf0 = xv.extract(0usize);
                                let xf1 = xv.extract(1usize);
                                let xf2 = xv.extract(2usize);
                                let xf3 = xv.extract(3usize);
                                sx[t] += xf0 + xf1 + xf2 + xf3;
                                d0[t] = fma(
                                    qa0_3,
                                    xf3,
                                    fma(qa0_2, xf2, fma(qa0_1, xf1, fma(qa0_0, xf0, d0[t]))),
                                );
                                d1[t] = fma(
                                    qa1_3,
                                    xf3,
                                    fma(qa1_2, xf2, fma(qa1_1, xf1, fma(qa1_0, xf0, d1[t]))),
                                );
                                d2[t] = fma(
                                    qa2_3,
                                    xf3,
                                    fma(qa2_2, xf2, fma(qa2_1, xf1, fma(qa2_0, xf0, d2[t]))),
                                );
                                d3[t] = fma(
                                    qa3_3,
                                    xf3,
                                    fma(qa3_2, xf2, fma(qa3_1, xf1, fma(qa3_0, xf0, d3[t]))),
                                );
                                db0[t] = fma(
                                    qb0_3,
                                    xf3,
                                    fma(qb0_2, xf2, fma(qb0_1, xf1, fma(qb0_0, xf0, db0[t]))),
                                );
                                db1[t] = fma(
                                    qb1_3,
                                    xf3,
                                    fma(qb1_2, xf2, fma(qb1_1, xf1, fma(qb1_0, xf0, db1[t]))),
                                );
                                db2[t] = fma(
                                    qb2_3,
                                    xf3,
                                    fma(qb2_2, xf2, fma(qb2_1, xf1, fma(qb2_0, xf0, db2[t]))),
                                );
                                db3[t] = fma(
                                    qb3_3,
                                    xf3,
                                    fma(qb3_2, xf2, fma(qb3_1, xf1, fma(qb3_0, xf0, db3[t]))),
                                );
                            }
                        }
                    }
                }
                #[unroll]
                for t in 0..comptime!(max_b as usize) {
                    if t < bc {
                        let bx = 1.5f32 * sx[t];
                        a0[t] = fma(s0, d0[t] - bx, fma(sr0, db0[t] - bx, a0[t]));
                        a1[t] = fma(s1, d1[t] - bx, fma(sr1, db1[t] - bx, a1[t]));
                        a2[t] = fma(s2, d2[t] - bx, fma(sr2, db2[t] - bx, a2[t]));
                        a3[t] = fma(s3, d3[t] - bx, fma(sr3, db3[t] - bx, a3[t]));
                    }
                }
            } else if comptime!(fmt_id == 3u32) {
                // U_PROG45: 4-bit plane_a (4 vec4/blk) + 1-bit plane_b (1 vec4/blk), bias 15.5
                let v1 = plane_b[rq * bpr + b_idx];
                let m0 = v1.extract(0usize);
                let m1 = v1.extract(1usize);
                let m2 = v1.extract(2usize);
                let m3 = v1.extract(3usize);
                #[unroll]
                for chunk in 0..4usize {
                    let v4 = plane_a[(rq * bpr + b_idx) * 4usize + chunk];
                    let w0 = v4.extract(0usize);
                    let w1 = v4.extract(1usize);
                    let w2 = v4.extract(2usize);
                    let w3 = v4.extract(3usize);
                    #[unroll]
                    for k4 in 0..2usize {
                        let sh4 = (k4 * 16usize) as u32;
                        let sh1 = (chunk * 8usize + k4 * 4usize) as u32;
                        let q0_0 = u32_to_f32_magic(
                            (((w0 >> sh4) & 15u32) << 1u32) | ((m0 >> sh1) & 1u32),
                        );
                        let q0_1 = u32_to_f32_magic(
                            (((w0 >> (sh4 + 4u32)) & 15u32) << 1u32)
                                | ((m0 >> (sh1 + 1u32)) & 1u32),
                        );
                        let q0_2 = u32_to_f32_magic(
                            (((w0 >> (sh4 + 8u32)) & 15u32) << 1u32)
                                | ((m0 >> (sh1 + 2u32)) & 1u32),
                        );
                        let q0_3 = u32_to_f32_magic(
                            (((w0 >> (sh4 + 12u32)) & 15u32) << 1u32)
                                | ((m0 >> (sh1 + 3u32)) & 1u32),
                        );
                        let q1_0 = u32_to_f32_magic(
                            (((w1 >> sh4) & 15u32) << 1u32) | ((m1 >> sh1) & 1u32),
                        );
                        let q1_1 = u32_to_f32_magic(
                            (((w1 >> (sh4 + 4u32)) & 15u32) << 1u32)
                                | ((m1 >> (sh1 + 1u32)) & 1u32),
                        );
                        let q1_2 = u32_to_f32_magic(
                            (((w1 >> (sh4 + 8u32)) & 15u32) << 1u32)
                                | ((m1 >> (sh1 + 2u32)) & 1u32),
                        );
                        let q1_3 = u32_to_f32_magic(
                            (((w1 >> (sh4 + 12u32)) & 15u32) << 1u32)
                                | ((m1 >> (sh1 + 3u32)) & 1u32),
                        );
                        let q2_0 = u32_to_f32_magic(
                            (((w2 >> sh4) & 15u32) << 1u32) | ((m2 >> sh1) & 1u32),
                        );
                        let q2_1 = u32_to_f32_magic(
                            (((w2 >> (sh4 + 4u32)) & 15u32) << 1u32)
                                | ((m2 >> (sh1 + 1u32)) & 1u32),
                        );
                        let q2_2 = u32_to_f32_magic(
                            (((w2 >> (sh4 + 8u32)) & 15u32) << 1u32)
                                | ((m2 >> (sh1 + 2u32)) & 1u32),
                        );
                        let q2_3 = u32_to_f32_magic(
                            (((w2 >> (sh4 + 12u32)) & 15u32) << 1u32)
                                | ((m2 >> (sh1 + 3u32)) & 1u32),
                        );
                        let q3_0 = u32_to_f32_magic(
                            (((w3 >> sh4) & 15u32) << 1u32) | ((m3 >> sh1) & 1u32),
                        );
                        let q3_1 = u32_to_f32_magic(
                            (((w3 >> (sh4 + 4u32)) & 15u32) << 1u32)
                                | ((m3 >> (sh1 + 1u32)) & 1u32),
                        );
                        let q3_2 = u32_to_f32_magic(
                            (((w3 >> (sh4 + 8u32)) & 15u32) << 1u32)
                                | ((m3 >> (sh1 + 2u32)) & 1u32),
                        );
                        let q3_3 = u32_to_f32_magic(
                            (((w3 >> (sh4 + 12u32)) & 15u32) << 1u32)
                                | ((m3 >> (sh1 + 3u32)) & 1u32),
                        );
                        let xb = b_idx * 8usize + chunk * 2usize + k4;
                        #[unroll]
                        for t in 0..comptime!(max_b as usize) {
                            if t < bc {
                                let xv = x_rot[(t_base + t) * vec4_cols + xb];
                                let xf0 = xv.extract(0usize);
                                let xf1 = xv.extract(1usize);
                                let xf2 = xv.extract(2usize);
                                let xf3 = xv.extract(3usize);
                                sx[t] += xf0 + xf1 + xf2 + xf3;
                                d0[t] = fma(
                                    q0_3,
                                    xf3,
                                    fma(q0_2, xf2, fma(q0_1, xf1, fma(q0_0, xf0, d0[t]))),
                                );
                                d1[t] = fma(
                                    q1_3,
                                    xf3,
                                    fma(q1_2, xf2, fma(q1_1, xf1, fma(q1_0, xf0, d1[t]))),
                                );
                                d2[t] = fma(
                                    q2_3,
                                    xf3,
                                    fma(q2_2, xf2, fma(q2_1, xf1, fma(q2_0, xf0, d2[t]))),
                                );
                                d3[t] = fma(
                                    q3_3,
                                    xf3,
                                    fma(q3_2, xf2, fma(q3_1, xf1, fma(q3_0, xf0, d3[t]))),
                                );
                            }
                        }
                    }
                }
                #[unroll]
                for t in 0..comptime!(max_b as usize) {
                    if t < bc {
                        let bx = 15.5f32 * sx[t];
                        a0[t] = fma(s0, d0[t] - bx, a0[t]);
                        a1[t] = fma(s1, d1[t] - bx, a1[t]);
                        a2[t] = fma(s2, d2[t] - bx, a2[t]);
                        a3[t] = fma(s3, d3[t] - bx, a3[t]);
                    }
                }
            } else if comptime!(fmt_id == 4u32) {
                // U_PROG46: 4-bit plane_a (4 vec4/blk) + 2-bit plane_b (2 vec4/blk), bias 31.5
                #[unroll]
                for half in 0..2usize {
                    let vb2 = plane_b[(rq * bpr + b_idx) * 2usize + half];
                    let b2_0 = vb2.extract(0usize);
                    let b2_1 = vb2.extract(1usize);
                    let b2_2 = vb2.extract(2usize);
                    let b2_3 = vb2.extract(3usize);
                    #[unroll]
                    for c_sub in 0..2usize {
                        let chunk = half * 2usize + c_sub;
                        let v4 = plane_a[(rq * bpr + b_idx) * 4usize + chunk];
                        let w0 = v4.extract(0usize);
                        let w1 = v4.extract(1usize);
                        let w2 = v4.extract(2usize);
                        let w3 = v4.extract(3usize);
                        #[unroll]
                        for k4 in 0..2usize {
                            let sh4 = (k4 * 16usize) as u32;
                            let sh2 = (c_sub * 16usize + k4 * 8usize) as u32;
                            let q0_0 = u32_to_f32_magic(
                                (((w0 >> sh4) & 15u32) << 2u32) | ((b2_0 >> sh2) & 3u32),
                            );
                            let q0_1 = u32_to_f32_magic(
                                (((w0 >> (sh4 + 4u32)) & 15u32) << 2u32)
                                    | ((b2_0 >> (sh2 + 2u32)) & 3u32),
                            );
                            let q0_2 = u32_to_f32_magic(
                                (((w0 >> (sh4 + 8u32)) & 15u32) << 2u32)
                                    | ((b2_0 >> (sh2 + 4u32)) & 3u32),
                            );
                            let q0_3 = u32_to_f32_magic(
                                (((w0 >> (sh4 + 12u32)) & 15u32) << 2u32)
                                    | ((b2_0 >> (sh2 + 6u32)) & 3u32),
                            );
                            let q1_0 = u32_to_f32_magic(
                                (((w1 >> sh4) & 15u32) << 2u32) | ((b2_1 >> sh2) & 3u32),
                            );
                            let q1_1 = u32_to_f32_magic(
                                (((w1 >> (sh4 + 4u32)) & 15u32) << 2u32)
                                    | ((b2_1 >> (sh2 + 2u32)) & 3u32),
                            );
                            let q1_2 = u32_to_f32_magic(
                                (((w1 >> (sh4 + 8u32)) & 15u32) << 2u32)
                                    | ((b2_1 >> (sh2 + 4u32)) & 3u32),
                            );
                            let q1_3 = u32_to_f32_magic(
                                (((w1 >> (sh4 + 12u32)) & 15u32) << 2u32)
                                    | ((b2_1 >> (sh2 + 6u32)) & 3u32),
                            );
                            let q2_0 = u32_to_f32_magic(
                                (((w2 >> sh4) & 15u32) << 2u32) | ((b2_2 >> sh2) & 3u32),
                            );
                            let q2_1 = u32_to_f32_magic(
                                (((w2 >> (sh4 + 4u32)) & 15u32) << 2u32)
                                    | ((b2_2 >> (sh2 + 2u32)) & 3u32),
                            );
                            let q2_2 = u32_to_f32_magic(
                                (((w2 >> (sh4 + 8u32)) & 15u32) << 2u32)
                                    | ((b2_2 >> (sh2 + 4u32)) & 3u32),
                            );
                            let q2_3 = u32_to_f32_magic(
                                (((w2 >> (sh4 + 12u32)) & 15u32) << 2u32)
                                    | ((b2_2 >> (sh2 + 6u32)) & 3u32),
                            );
                            let q3_0 = u32_to_f32_magic(
                                (((w3 >> sh4) & 15u32) << 2u32) | ((b2_3 >> sh2) & 3u32),
                            );
                            let q3_1 = u32_to_f32_magic(
                                (((w3 >> (sh4 + 4u32)) & 15u32) << 2u32)
                                    | ((b2_3 >> (sh2 + 2u32)) & 3u32),
                            );
                            let q3_2 = u32_to_f32_magic(
                                (((w3 >> (sh4 + 8u32)) & 15u32) << 2u32)
                                    | ((b2_3 >> (sh2 + 4u32)) & 3u32),
                            );
                            let q3_3 = u32_to_f32_magic(
                                (((w3 >> (sh4 + 12u32)) & 15u32) << 2u32)
                                    | ((b2_3 >> (sh2 + 6u32)) & 3u32),
                            );
                            let xb = b_idx * 8usize + chunk * 2usize + k4;
                            #[unroll]
                            for t in 0..comptime!(max_b as usize) {
                                if t < bc {
                                    let xv = x_rot[(t_base + t) * vec4_cols + xb];
                                    let xf0 = xv.extract(0usize);
                                    let xf1 = xv.extract(1usize);
                                    let xf2 = xv.extract(2usize);
                                    let xf3 = xv.extract(3usize);
                                    sx[t] += xf0 + xf1 + xf2 + xf3;
                                    d0[t] = fma(
                                        q0_3,
                                        xf3,
                                        fma(q0_2, xf2, fma(q0_1, xf1, fma(q0_0, xf0, d0[t]))),
                                    );
                                    d1[t] = fma(
                                        q1_3,
                                        xf3,
                                        fma(q1_2, xf2, fma(q1_1, xf1, fma(q1_0, xf0, d1[t]))),
                                    );
                                    d2[t] = fma(
                                        q2_3,
                                        xf3,
                                        fma(q2_2, xf2, fma(q2_1, xf1, fma(q2_0, xf0, d2[t]))),
                                    );
                                    d3[t] = fma(
                                        q3_3,
                                        xf3,
                                        fma(q3_2, xf2, fma(q3_1, xf1, fma(q3_0, xf0, d3[t]))),
                                    );
                                }
                            }
                        }
                    }
                }
                #[unroll]
                for t in 0..comptime!(max_b as usize) {
                    if t < bc {
                        let bx = 31.5f32 * sx[t];
                        a0[t] = fma(s0, d0[t] - bx, a0[t]);
                        a1[t] = fma(s1, d1[t] - bx, a1[t]);
                        a2[t] = fma(s2, d2[t] - bx, a2[t]);
                        a3[t] = fma(s3, d3[t] - bx, a3[t]);
                    }
                }
            } else {
                // U8_H: signed int8 (8 vec4/blk), zero bias
                #[unroll]
                for kq in 0..8usize {
                    let vq = plane_a[(rq * bpr + b_idx) * 8usize + kq];
                    let w0 = vq.extract(0usize);
                    let w1 = vq.extract(1usize);
                    let w2 = vq.extract(2usize);
                    let w3 = vq.extract(3usize);
                    let q0_0 = f32::cast_from(i8_low_to_i32(w0));
                    let q0_1 = f32::cast_from(i8_low_to_i32(w0 >> 8u32));
                    let q0_2 = f32::cast_from(i8_low_to_i32(w0 >> 16u32));
                    let q0_3 = f32::cast_from(i8_low_to_i32(w0 >> 24u32));
                    let q1_0 = f32::cast_from(i8_low_to_i32(w1));
                    let q1_1 = f32::cast_from(i8_low_to_i32(w1 >> 8u32));
                    let q1_2 = f32::cast_from(i8_low_to_i32(w1 >> 16u32));
                    let q1_3 = f32::cast_from(i8_low_to_i32(w1 >> 24u32));
                    let q2_0 = f32::cast_from(i8_low_to_i32(w2));
                    let q2_1 = f32::cast_from(i8_low_to_i32(w2 >> 8u32));
                    let q2_2 = f32::cast_from(i8_low_to_i32(w2 >> 16u32));
                    let q2_3 = f32::cast_from(i8_low_to_i32(w2 >> 24u32));
                    let q3_0 = f32::cast_from(i8_low_to_i32(w3));
                    let q3_1 = f32::cast_from(i8_low_to_i32(w3 >> 8u32));
                    let q3_2 = f32::cast_from(i8_low_to_i32(w3 >> 16u32));
                    let q3_3 = f32::cast_from(i8_low_to_i32(w3 >> 24u32));
                    let xb = b_idx * 8usize + kq;
                    #[unroll]
                    for t in 0..comptime!(max_b as usize) {
                        if t < bc {
                            let xv = x_rot[(t_base + t) * vec4_cols + xb];
                            let xf0 = xv.extract(0usize);
                            let xf1 = xv.extract(1usize);
                            let xf2 = xv.extract(2usize);
                            let xf3 = xv.extract(3usize);
                            d0[t] = fma(
                                q0_3,
                                xf3,
                                fma(q0_2, xf2, fma(q0_1, xf1, fma(q0_0, xf0, d0[t]))),
                            );
                            d1[t] = fma(
                                q1_3,
                                xf3,
                                fma(q1_2, xf2, fma(q1_1, xf1, fma(q1_0, xf0, d1[t]))),
                            );
                            d2[t] = fma(
                                q2_3,
                                xf3,
                                fma(q2_2, xf2, fma(q2_1, xf1, fma(q2_0, xf0, d2[t]))),
                            );
                            d3[t] = fma(
                                q3_3,
                                xf3,
                                fma(q3_2, xf2, fma(q3_1, xf1, fma(q3_0, xf0, d3[t]))),
                            );
                        }
                    }
                }
                #[unroll]
                for t in 0..comptime!(max_b as usize) {
                    if t < bc {
                        a0[t] = fma(s0, d0[t], a0[t]);
                        a1[t] = fma(s1, d1[t], a1[t]);
                        a2[t] = fma(s2, d2[t], a2[t]);
                        a3[t] = fma(s3, d3[t], a3[t]);
                    }
                }
            }
            b_idx += stride;
        }
    }

    #[unroll]
    for t in 0..comptime!(max_b as usize) {
        let r0 = plane_sum(a0[t]);
        let r1 = plane_sum(a1[t]);
        let r2 = plane_sum(a2[t]);
        let r3 = plane_sum(a3[t]);
        if t < bc && UNIT_POS_PLANE == 0u32 && row0 < rows_u {
            let base = (t_base + t) * rows_u + row0;
            out[base] = r0;
            if row0 + 1usize < rows_u {
                out[base + 1usize] = r1;
            }
            if row0 + 2usize < rows_u {
                out[base + 2usize] = r2;
            }
            if row0 + 3usize < rows_u {
                out[base + 3usize] = r3;
            }
        }
    }
}
