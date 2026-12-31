use super::*;

/// Wave32 FP16 WMMA fused HC Up-Collapse for `U_PROG24`:
/// `lo_rot [batch, hc_lr]` -> `up [4 * h, hc_lr]` (`U_PROG24`) -> sigmoid gate collapse with `xn [batch, 4, h]`
/// -> optional `cur [batch, h]` and/or `cur_fwht [batch, h]` (`FWHT_32` fused via warp shuffles).
/// Grid: `(h / 32, batch.div_ceil(32), 1)`, `CubeDim::new_1d(128)` (`4` Wave32 warps, one stream `s = p` per warp).
/// Shared memory fits in 32 KiB with either row stride.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_wmma_hc_up_collapse_w32_kernel(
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
    #[comptime] stride: usize,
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

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(32usize * stride));
    let mut sh_w = Shared::<[f16]>::new_slice(comptime!(128usize * stride));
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
    let x_sh_off = xm * stride + xk16 * 16usize;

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
            let z = f16::new(0.0);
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
            let w_sh_off = (pass * 32usize + w_r) * stride + w_k16_off;
            dequant_uprog24_half_magic(
                up_hi, up_lo, up_sc, &mut sh_w, true, row_off, rq, sc_sh, bpr, blk_idx, half,
                w_sh_off,
            );
        }
        sync_cube();

        let p_w_base = p * 32usize * stride;
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a0, sh_x.slice(k_off, 32usize * stride), stride as u32);
            cmma::load(
                &mut a1,
                sh_x.slice(16usize * stride + k_off, 32usize * stride),
                stride as u32,
            );
            cmma::load(
                &mut b0,
                sh_w.slice(p_w_base + k_off, 128usize * stride),
                stride as u32,
            );
            cmma::load(
                &mut b1,
                sh_w.slice(p_w_base + 16usize * stride + k_off, 128usize * stride),
                stride as u32,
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
/// Wave32 FP16 WMMA fused HC Up-Collapse v2 for `U_PROG24` (`hc == 4`, `h % 32 == 0`,
/// `cols % 64 == 0`): `64`-token x `32`-d tile, `CubeDim::new_1d(256)` (`8` Wave32 warps),
/// grid `(h / 32, batch.div_ceil(64), 1)`.
///
/// Each warp owns one stream and one 32-token half (`warp_s = p % 4`, `warp_t = p / 4`),
/// holding all four 16x16 accumulators (`M0/M1 x D0/D1`). After the K loop the 32 matrices
/// are committed once to `sh_out`; the collapse + `FWHT_32` epilogue then reads the four
/// stream gates by `(token, d)` directly and writes `cur`/`cur_fwht` without an `sh_cur`
/// round-trip. Weight dequant and weight L2 traffic halve vs the 32-token kernel.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_wmma_hc_up_collapse_w32_v2_kernel(
    up_hi: &[u32],
    up_lo: &[u32],
    up_sc: &[u32],
    lo_rot: &[Vector<f32, Const<4>>],
    xn: &[f32],
    streams: &[f32],
    inv_rms: &[f32],
    norm_w: &[f32],
    cur: &mut [f32],
    cur_fwht: &mut [f32],
    batch: u32,
    h: u32,
    cols: u32,
    #[comptime] write_cur: bool,
    #[comptime] write_cur_fwht: bool,
    #[comptime] norm_reconstruct: bool,
    #[comptime] stride: usize,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let warp_s = p % 4usize;
    let warp_t = p / 4usize;
    let d_base = (CUBE_POS_X as usize) * 32usize;
    let b_base = (CUBE_POS_Y as usize) * 64usize;
    let batch_u = batch as usize;
    let h_u = h as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(64usize * stride));
    let mut sh_w = Shared::<[f16]>::new_slice(comptime!(128usize * stride));
    let mut sh_out = Shared::<[f32]>::new_slice(comptime!(32usize * 256usize));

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

    // 16 threads/row x 16 rows x 4 passes = 64 tokens x 64 K columns (4 vec4s/thread/pass).
    let t_in_pass = tid / 16usize;
    let k_v = tid % 16usize;

    // 4 threads/row x 64 rows x 2 passes = 128 weight rows x 64 K columns.
    let w_r0 = tid / 4usize;
    let w_k = tid % 4usize;
    let blk_sub = w_k / 2usize;
    let half = w_k % 2usize;

    let stride_v4 = stride / 4usize;
    let full_tile = b_base + 64usize <= batch_u;
    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_vec_base = blk_base * 8usize + k_v;
        if full_tile {
            #[unroll]
            for pass in 0..4usize {
                let t_loc = pass * 16usize + t_in_pass;
                let gt = b_base + t_loc;
                let tx_off_v4 = t_loc * stride_v4 + k_v;
                let xv = lo_rot[gt * vec4_cols + x_vec_base];
                store_f16_vec4(&mut sh_x, tx_off_v4, xv);
            }
        } else {
            #[unroll]
            for pass in 0..4usize {
                let t_loc = pass * 16usize + t_in_pass;
                let gt = b_base + t_loc;
                let tx_off_v4 = t_loc * stride_v4 + k_v;
                if gt < batch_u {
                    let xv = lo_rot[gt * vec4_cols + x_vec_base];
                    store_f16_vec4(&mut sh_x, tx_off_v4, xv);
                } else {
                    store_zero_f16_vec4(&mut sh_x, tx_off_v4);
                }
            }
        }

        #[unroll]
        for pass in 0..2usize {
            let r_idx = pass * 64usize + w_r0;
            let stream = r_idx / 32usize;
            let d_local = r_idx % 32usize;
            let gr = stream * h_u + d_base + d_local;
            let rq = gr / 4usize;
            let sc_sh = ((gr & 3usize) * 8usize) as u32;
            let row_off = gr * bpr * 2usize;
            let w_off_v4 = r_idx * stride_v4 + w_k * 4usize;
            let blk_idx = blk_base + blk_sub;
            dequant_uprog24_half_magic_v4(
                up_hi, up_lo, up_sc, &mut sh_w, true, row_off, rq, sc_sh, bpr, blk_idx, half,
                w_off_v4,
            );
        }
        sync_cube();

        let x_m0_base = (warp_t * 32usize) * stride;
        let x_m1_base = (warp_t * 32usize + 16usize) * stride;
        let w_n0_base = (warp_s * 32usize) * stride;
        let w_n1_base = (warp_s * 32usize + 16usize) * stride;
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice(x_m0_base + k_off, x_m0_base + 32usize * stride),
                stride as u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice(x_m1_base + k_off, x_m0_base + 32usize * stride),
                stride as u32,
            );
            cmma::load(
                &mut b0,
                sh_w.slice(w_n0_base + k_off, 128usize * stride),
                stride as u32,
            );
            cmma::load(
                &mut b1,
                sh_w.slice(w_n1_base + k_off, 128usize * stride),
                stride as u32,
            );
            cmma::execute(&a0, &b0, &c00, &c00);
            cmma::execute(&a0, &b1, &c01, &c01);
            cmma::execute(&a1, &b0, &c10, &c10);
            cmma::execute(&a1, &b1, &c11, &c11);
        }
        sync_cube();
        blk_base += 2usize;
    }

    // Commit all 32 gate matrices (8 warps x 4 16x16 fragments) to LDS in one shot.
    let out_base = p * 1024usize;
    cmma::store(
        sh_out.slice_mut(out_base, out_base + 256usize),
        &c00,
        16u32,
        MatrixLayout::RowMajor,
    );
    cmma::store(
        sh_out.slice_mut(out_base + 256usize, out_base + 512usize),
        &c01,
        16u32,
        MatrixLayout::RowMajor,
    );
    cmma::store(
        sh_out.slice_mut(out_base + 512usize, out_base + 768usize),
        &c10,
        16u32,
        MatrixLayout::RowMajor,
    );
    cmma::store(
        sh_out.slice_mut(out_base + 768usize, out_base + 1024usize),
        &c11,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();

    let inv_hc = 0.25f32;
    let lane_u32 = lane as u32;
    let d_sub = lane / 16usize;
    let d16 = lane % 16usize;
    #[unroll]
    for pass in 0..8usize {
        let t_loc = pass * 8usize + p;
        let gm = b_base + t_loc;
        if gm < batch_u {
            let hb = t_loc / 32usize;
            let within = t_loc % 32usize;
            let m_sub = within / 16usize;
            let row_in_mat = within % 16usize;
            let elem = row_in_mat * 16usize + d16;
            let frag_off = (m_sub * 2usize + d_sub) * 256usize;
            let mut acc = 0.0f32;
            #[unroll]
            for s in 0..4usize {
                let g_v = sh_out[(hb * 4usize + s) * 1024usize + frag_off + elem];
                let sig = 1.0f32 / (1.0f32 + f32::exp(-g_v));
                let x_v = if comptime!(norm_reconstruct) {
                    (streams[(gm * 4usize + s) * h_u + d_base + lane] * inv_rms[gm * 4usize + s])
                        * norm_w[s * h_u + d_base + lane]
                } else {
                    xn[(gm * 4usize + s) * h_u + d_base + lane]
                };
                acc = fma(x_v, sig, acc);
            }
            let v = acc * inv_hc;
            if comptime!(write_cur) {
                cur[gm * h_u + d_base + lane] = v;
            }
            if comptime!(write_cur_fwht) {
                let rv = shuffle_fwht32_lane(v, lane_u32);
                cur_fwht[gm * h_u + d_base + lane] = rv;
            }
        }
    }
}

/// Launch Wave32 FP16 WMMA fused HC Up-Collapse for `U_PROG24` (`hc == 4`, `h % 32 == 0`, `cols % 64 == 0`).
#[allow(clippy::too_many_arguments)]
pub fn gemm_uprog24_wmma_hc_up_collapse_w32(
    dev: &Device,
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
    if hc_upv2_enabled() && dev.profile.max_shared_mem_bytes >= HC_UPV2_REQUIRED_LDS {
        let grid_y = batch.div_ceil(64) as u32;
        unsafe {
            gemm_uprog24_wmma_hc_up_collapse_w32_v2_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(256),
                up_hi.as_arg(),
                up_lo.as_arg(),
                up_sc.as_arg(),
                lo_rot.as_vec4_arg(),
                xn.as_arg(),
                xn.as_arg(),
                xn.as_arg(),
                xn.as_arg(),
                cur.as_arg(),
                cur_fwht.as_arg(),
                batch as u32,
                h as u32,
                cols as u32,
                write_cur,
                write_cur_fwht,
                false,
                super::super::wmma_stride(dev, 64),
            );
        }
        dev.record_launch();
        return true;
    }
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
            super::super::wmma_stride(dev, 64),
        );
    }
    dev.record_launch();
    true
}

/// Launch the v2 HC up/collapse kernel reconstructing normalized `xn` from
/// `streams * inv_rms * norm_w` inside the collapse epilogue (drops the f32 `xn` write).
#[allow(clippy::too_many_arguments)]
pub fn gemm_uprog24_wmma_hc_up_collapse_w32_slim(
    dev: &Device,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    lo_rot: &GpuBuffer,
    streams: &GpuBuffer,
    inv_rms: &GpuBuffer,
    norm_w: &GpuBuffer,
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
        || !hc_upv2_enabled()
        || dev.profile.max_shared_mem_bytes < HC_UPV2_REQUIRED_LDS
        || (cur_opt.is_none() && cur_fwht_opt.is_none())
    {
        return false;
    }
    let write_cur = cur_opt.is_some();
    let write_cur_fwht = cur_fwht_opt.is_some();
    let cur = cur_opt.unwrap_or_else(|| cur_fwht_opt.unwrap());
    let cur_fwht = cur_fwht_opt.unwrap_or_else(|| cur_opt.unwrap());
    let grid_x = (h / 32) as u32;
    let grid_y = batch.div_ceil(64) as u32;
    unsafe {
        gemm_uprog24_wmma_hc_up_collapse_w32_v2_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(grid_x, grid_y, 1),
            CubeDim::new_1d(256),
            up_hi.as_arg(),
            up_lo.as_arg(),
            up_sc.as_arg(),
            lo_rot.as_vec4_arg(),
            streams.as_arg(),
            streams.as_arg(),
            inv_rms.as_arg(),
            norm_w.as_arg(),
            cur.as_arg(),
            cur_fwht.as_arg(),
            batch as u32,
            h as u32,
            cols as u32,
            write_cur,
            write_cur_fwht,
            true,
            super::super::wmma_stride(dev, 64),
        );
    }
    dev.record_launch();
    true
}

/// Shared-memory footprint (`~57.5 KiB`) required by `gemm_uprog24_wmma_hc_up_collapse_w32_v2_kernel`.
/// Guards 32 KiB threadgroup-memory GPUs (including future Apple M5 Metal 4 `cooperative_tensor`)
/// onto the `27.9 KiB` v1 kernel instead of overflowing threadgroup memory.
const HC_UPV2_REQUIRED_LDS: usize = 60 * 1024;

fn hc_upv2_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if let Some(v) = crate::kernels::env::env_opt_bool("DUBU_QWEN4_HC_UPV2") {
            return v;
        }
        crate::kernels::env::env_bool("DUBU_QWEN4_HC_FAST", false)
    })
}
