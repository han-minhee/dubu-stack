use super::super::*;

/// Arbitrary-batch **U_PROG24 (4.25 bpw)** GEMM tiling `4` tokens per Z cube over Row-Pair weights.
#[cube(launch_unchecked)]
pub(in crate::kernels::quant) fn gemm_uprog24_full_tile4_kernel(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    x_rot: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    batch: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let plane_in_cube = (UNIT_POS_X as usize) / (PLANE_DIM as usize);
    let planes_per_cube = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let plane_id = cube_idx * planes_per_cube + plane_in_cube;

    let row0 = plane_id * 2usize;
    let row1 = row0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;
    let t0 = (CUBE_POS_Z as usize) * 4usize;
    let active_t = ((batch as usize) - t0).min(4usize);

    let mut acc0 = Array::<f32>::new(MAX_VERIFY_BATCH);
    let mut acc1 = Array::<f32>::new(MAX_VERIFY_BATCH);

    if row0 < rows_u {
        let r0_off = row0 * blocks_per_row * 2usize;
        let r1_off = row1 * blocks_per_row * 2usize;
        let rq = row0 / 4usize;
        let r_in_q = row0 % 4usize;

        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let s_packed = scales[rq * blocks_per_row + b_idx];
            let s0 = unpack_ue5m3(s_packed >> ((r_in_q * 8usize) as u32));
            let s1 = unpack_ue5m3(s_packed >> (((r_in_q + 1usize) * 8usize) as u32));

            let off = b_idx * 2usize;
            let mut d0 = Array::<f32>::new(MAX_VERIFY_BATCH);
            let mut d1 = Array::<f32>::new(MAX_VERIFY_BATCH);
            let mut sum_x = Array::<f32>::new(MAX_VERIFY_BATCH);

            for half in 0..2usize {
                let h0 = plane_hi[r0_off + off + half];
                let l0 = plane_lo[r0_off + off + half];
                let h1 = plane_hi[r1_off + off + half];
                let l1 = plane_lo[r1_off + off + half];
                let k_base = b_idx * 32usize + half * 16usize;
                for i in 0..16usize {
                    let sh = (i * 2usize) as u32;
                    let q0 = f32::cast_from((((h0 >> sh) & 3u32) << 2u32) | ((l0 >> sh) & 3u32));
                    let q1 = f32::cast_from((((h1 >> sh) & 3u32) << 2u32) | ((l1 >> sh) & 3u32));
                    for bt in 0..active_t {
                        let xv = x_rot[(t0 + bt) * cols_u + k_base + i];
                        sum_x[bt] = sum_x[bt] + xv;
                        d0[bt] = d0[bt] + q0 * xv;
                        d1[bt] = d1[bt] + q1 * xv;
                    }
                }
            }
            for bt in 0..active_t {
                acc0[bt] = acc0[bt] + s0 * (d0[bt] - 7.5f32 * sum_x[bt]);
                acc1[bt] = acc1[bt] + s1 * (d1[bt] - 7.5f32 * sum_x[bt]);
            }
            b_idx += stride;
        }
    }

    for bt in 0..active_t {
        let r0 = plane_sum(acc0[bt]);
        let r1 = plane_sum(acc1[bt]);
        if UNIT_POS_PLANE == 0u32 {
            let ob = (t0 + bt) * rows_u + row0;
            if row0 < rows_u {
                out[ob] = r0;
            }
            if row1 < rows_u {
                out[ob + 1usize] = r1;
            }
        }
    }
}

/// Spill-free single-token **U_PROG24 (4.25 bpw)** GEMV processing 4 output rows per wave with vec4 `x` loads.
#[cube(launch_unchecked)]
pub(in crate::kernels::quant) fn gemv_uprog24_full_row4_vec4_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let cube_idx = (CUBE_POS_Y as usize) * (cubes_x as usize) + (CUBE_POS_X as usize);
    let plane_in_cube = (UNIT_POS_X as usize) / (PLANE_DIM as usize);
    let planes_per_cube = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let plane_id = cube_idx * planes_per_cube + plane_in_cube;

    let row0 = plane_id * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let bpr = cols_u / 32usize;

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
        let o0 = row0 * bpr;
        let o1 = r1 * bpr;
        let o2 = r2 * bpr;
        let o3 = r3 * bpr;
        let rq = row0 / 4usize;

        let mut b_idx = lane;
        while b_idx < bpr {
            let s_packed = scales[rq * bpr + b_idx];
            let s0 = unpack_ue5m3(s_packed);
            let s1 = unpack_ue5m3(s_packed >> 8u32);
            let s2 = unpack_ue5m3(s_packed >> 16u32);
            let s3 = unpack_ue5m3(s_packed >> 24u32);

            let hv0 = plane_hi[o0 + b_idx];
            let lv0 = plane_lo[o0 + b_idx];
            let hv1 = plane_hi[o1 + b_idx];
            let lv1 = plane_lo[o1 + b_idx];
            let hv2 = plane_hi[o2 + b_idx];
            let lv2 = plane_lo[o2 + b_idx];
            let hv3 = plane_hi[o3 + b_idx];
            let lv3 = plane_lo[o3 + b_idx];

            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let h0 = hv0.extract(half);
                let l0 = lv0.extract(half);
                let h1 = hv1.extract(half);
                let l1 = lv1.extract(half);
                let h2 = hv2.extract(half);
                let l2 = lv2.extract(half);
                let h3 = hv3.extract(half);
                let l3 = lv3.extract(half);
                let xb = b_idx * 8usize + half * 4usize;

                #[unroll]
                for k4 in 0..4usize {
                    let xv = x_rot[xb + k4];
                    let xf0 = xv.extract(0usize);
                    let xf1 = xv.extract(1usize);
                    let xf2 = xv.extract(2usize);
                    let xf3 = xv.extract(3usize);
                    sum_x += xf0 + xf1 + xf2 + xf3;
                    let sh8 = (k4 * 8usize) as u32;

                    d0 = uprog24_dot4(h0 >> sh8, l0 >> sh8, xf0, xf1, xf2, xf3, d0);
                    d1 = uprog24_dot4(h1 >> sh8, l1 >> sh8, xf0, xf1, xf2, xf3, d1);
                    d2 = uprog24_dot4(h2 >> sh8, l2 >> sh8, xf0, xf1, xf2, xf3, d2);
                    d3 = uprog24_dot4(h3 >> sh8, l3 >> sh8, xf0, xf1, xf2, xf3, d3);
                }
            }
            let x_bias = 7.5f32 * sum_x;
            acc0 += s0 * (d0 - x_bias);
            acc1 += s1 * (d1 - x_bias);
            acc2 += s2 * (d2 - x_bias);
            acc3 += s3 * (d3 - x_bias);
            b_idx += stride;
        }
    }

    let r0 = plane_sum(acc0);
    let r1 = plane_sum(acc1);
    let r2 = plane_sum(acc2);
    let r3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = r0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = r1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = r2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = r3;
        }
    }
}
