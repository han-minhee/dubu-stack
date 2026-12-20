#[allow(unused_imports)]
use super::cmma8_metal::*;
#[allow(unused_imports)]
use super::f32_f16::*;
#[allow(unused_imports)]
use super::kquants::*;
#[allow(unused_imports)]
use super::tile_helpers::*;
#[allow(unused_imports)]
use super::wmma_q8::*;

use crate::backend::{GpuBuffer, UmaDevice};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

#[allow(unused_imports)]
use super::*;

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn cmma_i8_body(
    qs: &[u32],
    scales: &[f16],
    x_qs: &[u32],
    x_scales: &[f32],
    out: &mut [f32],
    sh_xq: &mut Shared<[u32]>,
    sh_wq: &mut Shared<[u32]>,
    sh_xd: &mut Shared<[f32]>,
    sh_wd: &mut Shared<[f32]>,
    sh_c: &mut Shared<[i32]>,
    tid: usize,
    p: usize,
    lane: usize,
    b_base: usize,
    r_base: usize,
    split_id: usize,
    batch_u: usize,
    rows_u: usize,
    cols_u: usize,
    qs_stride: usize,
    spr_f16: usize,
    t_start: usize,
    t_end: usize,
    #[comptime] wn_tiles: usize,
    #[comptime] elems_per_tile: usize,
    #[comptime] p_dim: usize,
) {
    let wn_groups = 8usize / wn_tiles;
    let wm = p / wn_groups;
    let wn = p % wn_groups;
    let b_off = wm * 32usize;
    let r_off = wn * (wn_tiles * 16usize);
    let sh_base = p * 256usize;
    let blocks_per_row = cols_u / 32usize;
    let x_words_per_row = blocks_per_row * 8usize;

    let mut acc = Array::<f32>::new(32usize);
    #[unroll]
    for i in 0..32usize {
        acc[i] = 0.0f32;
    }

    let mut a0_0 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1_0 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a0_1 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1_1 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b0 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut c_i32 = cmma::Matrix::<i32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0i32,
    );

    let r_load = tid / 8usize;
    let w_load = tid % 8usize;

    for blk in t_start..t_end {
        let blk_w = blk * 8usize + w_load;

        #[unroll]
        for pass in 0..2usize {
            let lr = pass * 32usize + r_load;
            let gb = b_base + lr;
            sh_xq[lr * 12usize + w_load] = if gb < batch_u {
                x_qs[gb * x_words_per_row + blk_w]
            } else {
                0u32
            };
        }
        #[unroll]
        for pass in 0..4usize {
            let lr = pass * 32usize + r_load;
            let gr = r_base + lr;
            sh_wq[lr * 12usize + w_load] = if gr < rows_u {
                qs[gr * qs_stride + blk_w]
            } else {
                0u32
            };
        }
        if tid < 64usize {
            let gb = b_base + tid;
            sh_xd[tid] = if gb < batch_u {
                x_scales[gb * blocks_per_row + blk]
            } else {
                0.0f32
            };
        }
        if tid < 128usize {
            let gr = r_base + tid;
            sh_wd[tid] = if gr < rows_u {
                f32::cast_from(scales[gr * spr_f16 + blk])
            } else {
                0.0f32
            };
        }
        sync_cube();

        let m0_off = b_off * 12usize;
        let m1_off = (b_off + 16usize) * 12usize;
        cmma::load(&mut a0_0, sh_xq.slice(m0_off, 768usize), 12u32);
        cmma::load(&mut a1_0, sh_xq.slice(m0_off + 4usize, 768usize), 12u32);
        cmma::load(&mut a0_1, sh_xq.slice(m1_off, 768usize), 12u32);
        cmma::load(&mut a1_1, sh_xq.slice(m1_off + 4usize, 768usize), 12u32);

        #[unroll]
        for n_tile in 0..wn_tiles {
            let n_row0 = r_off + n_tile * 16usize;
            let n_off = n_row0 * 12usize;
            cmma::load(&mut b0, sh_wq.slice(n_off, 1536usize), 12u32);
            cmma::load(&mut b1, sh_wq.slice(n_off + 4usize, 1536usize), 12u32);

            // M-tile 0
            cmma::fill(&mut c_i32, 0i32);
            cmma::execute(&a0_0, &b0, &c_i32, &c_i32);
            cmma::execute(&a1_0, &b1, &c_i32, &c_i32);
            cmma::store(
                sh_c.slice_mut(sh_base, sh_base + 256usize),
                &c_i32,
                16u32,
                MatrixLayout::RowMajor,
            );
            sync_plane();
            #[unroll]
            for e in 0..elems_per_tile {
                let idx = lane + e * p_dim;
                let lm = idx / 16usize;
                let ln = idx % 16usize;
                let d_pair = sh_xd[b_off + lm] * sh_wd[n_row0 + ln];
                let acc_idx = n_tile * elems_per_tile + e;
                acc[acc_idx] = fma(f32::cast_from(sh_c[sh_base + idx]), d_pair, acc[acc_idx]);
            }

            // M-tile 1
            cmma::fill(&mut c_i32, 0i32);
            cmma::execute(&a0_1, &b0, &c_i32, &c_i32);
            cmma::execute(&a1_1, &b1, &c_i32, &c_i32);
            cmma::store(
                sh_c.slice_mut(sh_base, sh_base + 256usize),
                &c_i32,
                16u32,
                MatrixLayout::RowMajor,
            );
            sync_plane();
            #[unroll]
            for e in 0..elems_per_tile {
                let idx = lane + e * p_dim;
                let lm = idx / 16usize;
                let ln = idx % 16usize;
                let d_pair = sh_xd[b_off + 16usize + lm] * sh_wd[n_row0 + ln];
                let acc_idx = (wn_tiles + n_tile) * elems_per_tile + e;
                acc[acc_idx] = fma(f32::cast_from(sh_c[sh_base + idx]), d_pair, acc[acc_idx]);
            }
        }
        sync_cube();
    }

    let out_base = split_id * batch_u * rows_u;
    #[unroll]
    for m_tile in 0..2usize {
        let m_row0 = b_off + m_tile * 16usize;
        #[unroll]
        for n_tile in 0..wn_tiles {
            let n_row0 = r_off + n_tile * 16usize;
            let tile_base = (m_tile * wn_tiles + n_tile) * elems_per_tile;
            #[unroll]
            for e in 0..elems_per_tile {
                let idx = lane + e * p_dim;
                let lm = idx / 16usize;
                let ln = idx % 16usize;
                let gm = b_base + m_row0 + lm;
                let gn = r_base + n_row0 + ln;
                if gm < batch_u && gn < rows_u {
                    out[out_base + gm * rows_u + gn] = acc[tile_base + e];
                }
            }
        }
    }
}

/// Native INT8 Cooperative Matrix (`16x16x16` `i8 x i8 -> i32`) Split-K 64x128x32 `Q8_0 x Q8_1` GEMM.
/// Uses 17.75 KiB LDS (3 WGs/CU) with zero in-LDS dequantization and `f32` scale accumulation.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q8_0_q8_1_cmma_i8_64x128_kernel(
    qs: &[u32],
    scales: &[f16],
    x_qs: &[u32],
    x_scales: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let qs_stride = qs_row_stride_u32 as usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let blocks_per_row = cols_u / 32usize;
    let chunk = blocks_per_row.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < blocks_per_row, t_end_raw, blocks_per_row);

    let mut sh_xq = Shared::<[u32]>::new_slice(768usize);
    let mut sh_wq = Shared::<[u32]>::new_slice(1536usize);
    let mut sh_xd = Shared::<[f32]>::new_slice(64usize);
    let mut sh_wd = Shared::<[f32]>::new_slice(128usize);
    let mut sh_c = Shared::<[i32]>::new_slice(2048usize);

    if PLANE_DIM == 32u32 {
        cmma_i8_body(
            qs, scales, x_qs, x_scales, out, &mut sh_xq, &mut sh_wq, &mut sh_xd, &mut sh_wd,
            &mut sh_c, tid, p, lane, b_base, r_base, split_id, batch_u, rows_u, cols_u, qs_stride,
            spr_f16, t_start, t_end, 2usize, 8usize, 32usize,
        );
    } else {
        cmma_i8_body(
            qs, scales, x_qs, x_scales, out, &mut sh_xq, &mut sh_wq, &mut sh_xd, &mut sh_wd,
            &mut sh_c, tid, p, lane, b_base, r_base, split_id, batch_u, rows_u, cols_u, qs_stride,
            spr_f16, t_start, t_end, 4usize, 4usize, 64usize,
        );
    }
}

/// Dedicated Wave64 64x128x64 INT8 Cooperative Matrix (`16x16x16` `i8 x i8 -> i32`) `Q8_0 x Q8_1` GEMM.
/// Uses single-buffered `sh_c` (`20.5 KiB` LDS -> 3 WGs/CU) and register software pipelining across K tiles.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q8_0_q8_1_cmma_i8_64x128_w64_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let blocks_per_row = cols_u / 32usize;
    let x_vec4_per_row = cols_u / 16usize;
    let k_tiles64 = cols_u / 64usize;
    let chunk = k_tiles64.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < k_tiles64, t_end_raw, k_tiles64);

    let mut sh_xq = Shared::<[u32]>::new_slice(1280usize);
    let mut sh_wq = Shared::<[u32]>::new_slice(2560usize);
    let mut sh_xd = Shared::<[f32]>::new_slice(128usize);
    let mut sh_wd = Shared::<[f32]>::new_slice(256usize);
    let mut sh_c = Shared::<[i32]>::new_slice(1024usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
    let b_off = wm * 32usize;
    let r_off = wn * 64usize;
    let sh_base = p * 256usize;
    let lane_m = lane / 16usize;
    let lane_n = lane % 16usize;

    let mut acc = Array::<f32>::new(32usize);
    #[unroll]
    for i in 0..32usize {
        acc[i] = 0.0f32;
    }

    let mut a0 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b0 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut c_mat = cmma::Matrix::<i32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0i32,
    );

    let r_load = tid / 4usize;
    let w_v = tid % 4usize;
    let gb_x = b_base + r_load;
    let gr0 = r_base + r_load;
    let gr1 = r_base + 64usize + r_load;
    let xd_sub = tid / 64usize;
    let xd_lm = tid % 64usize;
    let gb_xd = b_base + xd_lm;
    let wd_sub = tid / 128usize;
    let wd_ln = tid % 128usize;
    let gr_wd = r_base + wd_ln;

    if t_start < t_end {
        let mut blk = t_start;
        let blk2 = blk * 2usize;
        let mut xv_pref = if gb_x < batch_u {
            x_qs[gb_x * x_vec4_per_row + blk * 4usize + w_v]
        } else {
            Vector::new(0u32)
        };
        let mut wv0_pref = if gr0 < rows_u {
            qs[gr0 * vec4_w_stride + blk * 4usize + w_v]
        } else {
            Vector::new(0u32)
        };
        let mut wv1_pref = if gr1 < rows_u {
            qs[gr1 * vec4_w_stride + blk * 4usize + w_v]
        } else {
            Vector::new(0u32)
        };
        let mut xd_pref = if tid < 128usize && gb_xd < batch_u {
            x_scales[gb_xd * blocks_per_row + blk2 + xd_sub]
        } else {
            0.0f32
        };
        let mut wd_pref = if gr_wd < rows_u {
            f32::cast_from(scales[gr_wd * spr_f16 + blk2 + wd_sub])
        } else {
            0.0f32
        };

        while blk < t_end {
            let x_sh_off = r_load * 20usize + w_v * 4usize;
            let w_sh1 = (r_load + 64usize) * 20usize + w_v * 4usize;
            #[unroll]
            for c in 0..4usize {
                sh_xq[x_sh_off + c] = xv_pref.extract(c);
                sh_wq[x_sh_off + c] = wv0_pref.extract(c);
                sh_wq[w_sh1 + c] = wv1_pref.extract(c);
            }
            if tid < 128usize {
                sh_xd[tid] = xd_pref;
            }
            sh_wd[tid] = wd_pref;
            sync_cube();

            let next_blk = blk + 1usize;
            if next_blk < t_end {
                let next_blk2 = next_blk * 2usize;
                xv_pref = if gb_x < batch_u {
                    x_qs[gb_x * x_vec4_per_row + next_blk * 4usize + w_v]
                } else {
                    Vector::new(0u32)
                };
                wv0_pref = if gr0 < rows_u {
                    qs[gr0 * vec4_w_stride + next_blk * 4usize + w_v]
                } else {
                    Vector::new(0u32)
                };
                wv1_pref = if gr1 < rows_u {
                    qs[gr1 * vec4_w_stride + next_blk * 4usize + w_v]
                } else {
                    Vector::new(0u32)
                };
                if tid < 128usize {
                    xd_pref = if gb_xd < batch_u {
                        x_scales[gb_xd * blocks_per_row + next_blk2 + xd_sub]
                    } else {
                        0.0f32
                    };
                }
                wd_pref = if gr_wd < rows_u {
                    f32::cast_from(scales[gr_wd * spr_f16 + next_blk2 + wd_sub])
                } else {
                    0.0f32
                };
            }

            #[unroll]
            for sub_b in 0..2usize {
                let k_w = sub_b * 8usize;
                let xd_base = sub_b * 64usize + b_off;
                let wd_base = sub_b * 128usize;

                #[unroll]
                for m_tile in 0..2usize {
                    let m_row0 = b_off + m_tile * 16usize;
                    let m_off = m_row0 * 20usize + k_w;
                    let xd0 = sh_xd[xd_base + m_tile * 16usize + lane_m];
                    let xd1 = sh_xd[xd_base + m_tile * 16usize + lane_m + 4usize];
                    let xd2 = sh_xd[xd_base + m_tile * 16usize + lane_m + 8usize];
                    let xd3 = sh_xd[xd_base + m_tile * 16usize + lane_m + 12usize];
                    cmma::load(&mut a0, sh_xq.slice(m_off, 1280usize), 20u32);
                    cmma::load(&mut a1, sh_xq.slice(m_off + 4usize, 1280usize), 20u32);

                    #[unroll]
                    for n_tile in 0..4usize {
                        let n_row0 = r_off + n_tile * 16usize;
                        let n_off = n_row0 * 20usize + k_w;
                        let wd_n = sh_wd[wd_base + n_row0 + lane_n];
                        cmma::load(&mut b0, sh_wq.slice(n_off, 2560usize), 20u32);
                        cmma::load(&mut b1, sh_wq.slice(n_off + 4usize, 2560usize), 20u32);

                        cmma::fill(&mut c_mat, 0i32);
                        cmma::execute(&a0, &b0, &c_mat, &c_mat);
                        cmma::execute(&a1, &b1, &c_mat, &c_mat);
                        cmma::store(
                            sh_c.slice_mut(sh_base, sh_base + 256usize),
                            &c_mat,
                            16u32,
                            MatrixLayout::RowMajor,
                        );
                        sync_plane();

                        let base = (m_tile * 4usize + n_tile) * 4usize;
                        acc[base] =
                            fma(f32::cast_from(sh_c[sh_base + lane]), xd0 * wd_n, acc[base]);
                        acc[base + 1usize] = fma(
                            f32::cast_from(sh_c[sh_base + lane + 64usize]),
                            xd1 * wd_n,
                            acc[base + 1usize],
                        );
                        acc[base + 2usize] = fma(
                            f32::cast_from(sh_c[sh_base + lane + 128usize]),
                            xd2 * wd_n,
                            acc[base + 2usize],
                        );
                        acc[base + 3usize] = fma(
                            f32::cast_from(sh_c[sh_base + lane + 192usize]),
                            xd3 * wd_n,
                            acc[base + 3usize],
                        );
                    }
                }
            }
            sync_cube();
            blk = next_blk;
        }
    }

    let out_base = split_id * batch_u * rows_u;
    #[unroll]
    for m_tile in 0..2usize {
        let m_row0 = b_off + m_tile * 16usize;
        #[unroll]
        for n_tile in 0..4usize {
            let n_row0 = r_off + n_tile * 16usize;
            let tile_base = (m_tile * 4usize + n_tile) * 4usize;
            #[unroll]
            for e in 0..4usize {
                let idx = lane + e * 64usize;
                let lm = idx / 16usize;
                let ln = idx % 16usize;
                let gm = b_base + m_row0 + lm;
                let gn = r_base + n_row0 + ln;
                if gm < batch_u && gn < rows_u {
                    out[out_base + gm * rows_u + gn] = acc[tile_base + e];
                }
            }
        }
    }
}

/// Fused Qwen 4 `hc_up` (`[hc * h, hc_lr]` Q8_0) + stream collapse + optional `Q8_1` epilogue (`Wave64` CMMA `i8`).
/// Computes `cur[t, d] = (1 / hc) * sum_{s=0..hc-1} xn[(t * hc + s) * h + d] * sigmoid(dot(lo_q8[t], up_w[s * h + d]))`,
/// eliminating intermediate `[batch, hc * h]` DRAM traffic (`q4_hc_gate`) and a separate `qwen4_hc_collapse_gated_q8_1` launch.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q8_0_q8_1_cmma_i8_hc_up_collapse_w64_kernel(
    up_qs: &[Vector<u32, Const<4>>],
    up_scales: &[f16],
    lo_q8_qs: &[Vector<u32, Const<4>>],
    lo_q8_scales: &[f32],
    xn: &[f32],
    cur: &mut [f32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    batch: u32,
    hc: u32,
    h: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] write_f32: bool,
    #[comptime] write_q8_1: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let d_base = (CUBE_POS_X as usize) * 128usize;
    let b_base = (CUBE_POS_Y as usize) * 64usize;
    let batch_u = batch as usize;
    let hc_u = hc as usize;
    let h_u = h as usize;
    let rows_u = hc_u * h_u;
    let cols_u = cols as usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let blocks_per_row = cols_u / 32usize;
    let x_vec4_per_row = cols_u / 16usize;
    let k_tiles64 = cols_u / 64usize;

    let mut sh_xq = Shared::<[u32]>::new_slice(1280usize);
    let mut sh_wq = Shared::<[u32]>::new_slice(2560usize);
    let mut sh_xd = Shared::<[f32]>::new_slice(128usize);
    let mut sh_wd = Shared::<[f32]>::new_slice(256usize);
    let mut sh_c = Shared::<[i32]>::new_slice(1024usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
    let b_off = wm * 32usize;
    let r_off = wn * 64usize;
    let sh_base = p * 256usize;
    let lane_m = lane / 16usize;
    let lane_n = lane % 16usize;

    let mut cur_acc = Array::<f32>::new(32usize);
    #[unroll]
    for i in 0..32usize {
        cur_acc[i] = 0.0f32;
    }

    let mut a0 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b0 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut c_mat = cmma::Matrix::<i32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0i32,
    );

    let r_load = tid / 4usize;
    let w_v = tid % 4usize;
    let gb_x = b_base + r_load;
    let xd_sub = tid / 64usize;
    let xd_lm = tid % 64usize;
    let gb_xd = b_base + xd_lm;
    let wd_sub = tid / 128usize;
    let wd_ln = tid % 128usize;

    for s in 0..hc_u {
        let r_base = s * h_u + d_base;
        let gr0 = r_base + r_load;
        let gr1 = r_base + 64usize + r_load;
        let gr_wd = r_base + wd_ln;

        let mut gate_acc = Array::<f32>::new(32usize);
        #[unroll]
        for i in 0..32usize {
            gate_acc[i] = 0.0f32;
        }

        if k_tiles64 > 0usize {
            let mut blk = 0usize;
            let mut xv_pref = if gb_x < batch_u {
                lo_q8_qs[gb_x * x_vec4_per_row + w_v]
            } else {
                Vector::new(0u32)
            };
            let mut wv0_pref = if gr0 < rows_u {
                up_qs[gr0 * vec4_w_stride + w_v]
            } else {
                Vector::new(0u32)
            };
            let mut wv1_pref = if gr1 < rows_u {
                up_qs[gr1 * vec4_w_stride + w_v]
            } else {
                Vector::new(0u32)
            };
            let mut xd_pref = if tid < 128usize && gb_xd < batch_u {
                lo_q8_scales[gb_xd * blocks_per_row + xd_sub]
            } else {
                0.0f32
            };
            let mut wd_pref = if gr_wd < rows_u {
                f32::cast_from(up_scales[gr_wd * spr_f16 + wd_sub])
            } else {
                0.0f32
            };

            while blk < k_tiles64 {
                let x_sh_off = r_load * 20usize + w_v * 4usize;
                let w_sh1 = (r_load + 64usize) * 20usize + w_v * 4usize;
                #[unroll]
                for c in 0..4usize {
                    sh_xq[x_sh_off + c] = xv_pref.extract(c);
                    sh_wq[x_sh_off + c] = wv0_pref.extract(c);
                    sh_wq[w_sh1 + c] = wv1_pref.extract(c);
                }
                if tid < 128usize {
                    sh_xd[tid] = xd_pref;
                }
                sh_wd[tid] = wd_pref;
                sync_cube();

                let next_blk = blk + 1usize;
                if next_blk < k_tiles64 {
                    let next_blk2 = next_blk * 2usize;
                    xv_pref = if gb_x < batch_u {
                        lo_q8_qs[gb_x * x_vec4_per_row + next_blk * 4usize + w_v]
                    } else {
                        Vector::new(0u32)
                    };
                    wv0_pref = if gr0 < rows_u {
                        up_qs[gr0 * vec4_w_stride + next_blk * 4usize + w_v]
                    } else {
                        Vector::new(0u32)
                    };
                    wv1_pref = if gr1 < rows_u {
                        up_qs[gr1 * vec4_w_stride + next_blk * 4usize + w_v]
                    } else {
                        Vector::new(0u32)
                    };
                    if tid < 128usize {
                        xd_pref = if gb_xd < batch_u {
                            lo_q8_scales[gb_xd * blocks_per_row + next_blk2 + xd_sub]
                        } else {
                            0.0f32
                        };
                    }
                    wd_pref = if gr_wd < rows_u {
                        f32::cast_from(up_scales[gr_wd * spr_f16 + next_blk2 + wd_sub])
                    } else {
                        0.0f32
                    };
                }

                #[unroll]
                for sub_b in 0..2usize {
                    let k_w = sub_b * 8usize;
                    let xd_base = sub_b * 64usize + b_off;
                    let wd_base = sub_b * 128usize;

                    #[unroll]
                    for m_tile in 0..2usize {
                        let m_row0 = b_off + m_tile * 16usize;
                        let m_off = m_row0 * 20usize + k_w;
                        let xd0 = sh_xd[xd_base + m_tile * 16usize + lane_m];
                        let xd1 = sh_xd[xd_base + m_tile * 16usize + lane_m + 4usize];
                        let xd2 = sh_xd[xd_base + m_tile * 16usize + lane_m + 8usize];
                        let xd3 = sh_xd[xd_base + m_tile * 16usize + lane_m + 12usize];
                        cmma::load(&mut a0, sh_xq.slice(m_off, 1280usize), 20u32);
                        cmma::load(&mut a1, sh_xq.slice(m_off + 4usize, 1280usize), 20u32);

                        #[unroll]
                        for n_tile in 0..4usize {
                            let n_row0 = r_off + n_tile * 16usize;
                            let n_off = n_row0 * 20usize + k_w;
                            let wd_n = sh_wd[wd_base + n_row0 + lane_n];
                            cmma::load(&mut b0, sh_wq.slice(n_off, 2560usize), 20u32);
                            cmma::load(&mut b1, sh_wq.slice(n_off + 4usize, 2560usize), 20u32);

                            cmma::fill(&mut c_mat, 0i32);
                            cmma::execute(&a0, &b0, &c_mat, &c_mat);
                            cmma::execute(&a1, &b1, &c_mat, &c_mat);
                            cmma::store(
                                sh_c.slice_mut(sh_base, sh_base + 256usize),
                                &c_mat,
                                16u32,
                                MatrixLayout::RowMajor,
                            );
                            sync_plane();

                            let base = (m_tile * 4usize + n_tile) * 4usize;
                            gate_acc[base] = fma(
                                f32::cast_from(sh_c[sh_base + lane]),
                                xd0 * wd_n,
                                gate_acc[base],
                            );
                            gate_acc[base + 1usize] = fma(
                                f32::cast_from(sh_c[sh_base + lane + 64usize]),
                                xd1 * wd_n,
                                gate_acc[base + 1usize],
                            );
                            gate_acc[base + 2usize] = fma(
                                f32::cast_from(sh_c[sh_base + lane + 128usize]),
                                xd2 * wd_n,
                                gate_acc[base + 2usize],
                            );
                            gate_acc[base + 3usize] = fma(
                                f32::cast_from(sh_c[sh_base + lane + 192usize]),
                                xd3 * wd_n,
                                gate_acc[base + 3usize],
                            );
                        }
                    }
                }
                sync_cube();
                blk = next_blk;
            }
        }

        #[unroll]
        for m_tile in 0..2usize {
            let m_row0 = b_off + m_tile * 16usize;
            #[unroll]
            for n_tile in 0..4usize {
                let n_row0 = r_off + n_tile * 16usize;
                let tile_base = (m_tile * 4usize + n_tile) * 4usize;
                #[unroll]
                for e in 0..4usize {
                    let gm = b_base + m_row0 + lane_m + e * 4usize;
                    let gd = d_base + n_row0 + lane_n;
                    if gm < batch_u && gd < h_u {
                        let sig = 1.0f32 / (1.0f32 + f32::exp(-gate_acc[tile_base + e]));
                        cur_acc[tile_base + e] =
                            fma(xn[(gm * hc_u + s) * h_u + gd], sig, cur_acc[tile_base + e]);
                    }
                }
            }
        }
    }

    let inv_hc = 1.0f32 / f32::cast_from(hc);
    #[unroll]
    for i in 0..32usize {
        cur_acc[i] *= inv_hc;
    }

    if write_f32 {
        #[unroll]
        for m_tile in 0..2usize {
            let m_row0 = b_off + m_tile * 16usize;
            #[unroll]
            for n_tile in 0..4usize {
                let n_row0 = r_off + n_tile * 16usize;
                let tile_base = (m_tile * 4usize + n_tile) * 4usize;
                #[unroll]
                for e in 0..4usize {
                    let gm = b_base + m_row0 + lane_m + e * 4usize;
                    let gd = d_base + n_row0 + lane_n;
                    if gm < batch_u && gd < h_u {
                        cur[gm * h_u + gd] = cur_acc[tile_base + e];
                    }
                }
            }
        }
    }

    if write_q8_1 {
        let blocks_h = h_u / 32usize;
        #[unroll]
        for m_tile in 0..2usize {
            let m_row0 = b_off + m_tile * 16usize;
            #[unroll]
            for e in 0..4usize {
                let gm = b_base + m_row0 + lane_m + e * 4usize;
                #[unroll]
                for pair in 0..2usize {
                    let blk = (d_base + r_off) / 32usize + pair;
                    let v0 = cur_acc[(m_tile * 4usize + pair * 2usize) * 4usize + e];
                    let v1 = cur_acc[(m_tile * 4usize + pair * 2usize + 1usize) * 4usize + e];
                    let mut amax = f32::max(f32::abs(v0), f32::abs(v1));
                    amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
                    amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
                    amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
                    amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));

                    let d = amax / 127.0f32;
                    let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
                    let q0 =
                        i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
                    let q1 =
                        i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));

                    let b0_0 = u32::reinterpret(q0) & 0xFFu32;
                    let p0_lo = b0_0 | (plane_shuffle_xor(b0_0, 1u32) << 8u32);
                    let packed0 = p0_lo | (plane_shuffle_xor(p0_lo, 2u32) << 16u32);

                    let b1_0 = u32::reinterpret(q1) & 0xFFu32;
                    let p1_lo = b1_0 | (plane_shuffle_xor(b1_0, 1u32) << 8u32);
                    let packed1 = p1_lo | (plane_shuffle_xor(p1_lo, 2u32) << 16u32);

                    if gm < batch_u && (lane_n % 4usize) == 0usize {
                        let q_off = (gm * blocks_h + blk) * 8usize + lane_n / 4usize;
                        if lane_n == 0usize {
                            out_q8_scales[gm * blocks_h + blk] = d;
                        }
                        out_q8_qs[q_off] = packed0;
                        out_q8_qs[q_off + 4usize] = packed1;
                    }
                }
            }
        }
    }
}

/// Dedicated 512-thread (8-warp) Wave64 128x128x64 INT8 Cooperative Matrix (`16x16x16` `i8 x i8 -> i32`)
/// `Q8_0 x Q8_1` GEMM (`30.0 KiB` LDS -> 2 WGs/CU = 16 waves/CU, `32` acc VGPRs/lane, single-pass loads + prefetch).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q8_0_q8_1_cmma_i8_128x128_w64_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 128usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let blocks_per_row = cols_u / 32usize;
    let x_vec4_per_row = cols_u / 16usize;
    let k_tiles64 = cols_u / 64usize;
    let chunk = k_tiles64.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < k_tiles64, t_end_raw, k_tiles64);

    let mut sh_xq = Shared::<[u32]>::new_slice(2560usize);
    let mut sh_wq = Shared::<[u32]>::new_slice(2560usize);
    let mut sh_xd = Shared::<[f32]>::new_slice(256usize);
    let mut sh_wd = Shared::<[f32]>::new_slice(256usize);
    let mut sh_c = Shared::<[i32]>::new_slice(2048usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
    let b_off = wm * 32usize;
    let r_off = wn * 64usize;
    let sh_base = p * 256usize;
    let lane_m = lane / 16usize;
    let lane_n = lane % 16usize;

    let mut acc = Array::<f32>::new(32usize);
    #[unroll]
    for i in 0..32usize {
        acc[i] = 0.0f32;
    }

    let mut a0 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b0 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut c_mat = cmma::Matrix::<i32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0i32,
    );

    let r_load = tid / 4usize;
    let w_v = tid % 4usize;
    let gb_x = b_base + r_load;
    let gr_w = r_base + r_load;
    let is_xd = tid < 256usize;
    let sc_sub = (tid % 256usize) / 128usize;
    let sc_ln = tid % 128usize;
    let gb_sc = b_base + sc_ln;
    let gr_sc = r_base + sc_ln;

    if t_start < t_end {
        let mut blk = t_start;
        let blk2 = blk * 2usize;
        let mut xv_pref = if gb_x < batch_u {
            x_qs[gb_x * x_vec4_per_row + blk * 4usize + w_v]
        } else {
            Vector::new(0u32)
        };
        let mut wv_pref = if gr_w < rows_u {
            qs[gr_w * vec4_w_stride + blk * 4usize + w_v]
        } else {
            Vector::new(0u32)
        };
        let mut sc_pref = if is_xd {
            if gb_sc < batch_u {
                x_scales[gb_sc * blocks_per_row + blk2 + sc_sub]
            } else {
                0.0f32
            }
        } else if gr_sc < rows_u {
            f32::cast_from(scales[gr_sc * spr_f16 + blk2 + sc_sub])
        } else {
            0.0f32
        };

        while blk < t_end {
            let sh_off = r_load * 20usize + w_v * 4usize;
            #[unroll]
            for c in 0..4usize {
                sh_xq[sh_off + c] = xv_pref.extract(c);
                sh_wq[sh_off + c] = wv_pref.extract(c);
            }
            if is_xd {
                sh_xd[tid] = sc_pref;
            } else {
                sh_wd[tid - 256usize] = sc_pref;
            }
            sync_cube();

            let next_blk = blk + 1usize;
            if next_blk < t_end {
                let next_blk2 = next_blk * 2usize;
                xv_pref = if gb_x < batch_u {
                    x_qs[gb_x * x_vec4_per_row + next_blk * 4usize + w_v]
                } else {
                    Vector::new(0u32)
                };
                wv_pref = if gr_w < rows_u {
                    qs[gr_w * vec4_w_stride + next_blk * 4usize + w_v]
                } else {
                    Vector::new(0u32)
                };
                sc_pref = if is_xd {
                    if gb_sc < batch_u {
                        x_scales[gb_sc * blocks_per_row + next_blk2 + sc_sub]
                    } else {
                        0.0f32
                    }
                } else if gr_sc < rows_u {
                    f32::cast_from(scales[gr_sc * spr_f16 + next_blk2 + sc_sub])
                } else {
                    0.0f32
                };
            }

            #[unroll]
            for sub_b in 0..2usize {
                let k_w = sub_b * 8usize;
                let xd_base = sub_b * 128usize + b_off;
                let wd_base = sub_b * 128usize;

                #[unroll]
                for m_tile in 0..2usize {
                    let m_row0 = b_off + m_tile * 16usize;
                    let m_off = m_row0 * 20usize + k_w;
                    let xd0 = sh_xd[xd_base + m_tile * 16usize + lane_m];
                    let xd1 = sh_xd[xd_base + m_tile * 16usize + lane_m + 4usize];
                    let xd2 = sh_xd[xd_base + m_tile * 16usize + lane_m + 8usize];
                    let xd3 = sh_xd[xd_base + m_tile * 16usize + lane_m + 12usize];
                    cmma::load(&mut a0, sh_xq.slice(m_off, 2560usize), 20u32);
                    cmma::load(&mut a1, sh_xq.slice(m_off + 4usize, 2560usize), 20u32);

                    #[unroll]
                    for n_tile in 0..4usize {
                        let n_row0 = r_off + n_tile * 16usize;
                        let n_off = n_row0 * 20usize + k_w;
                        let wd_n = sh_wd[wd_base + n_row0 + lane_n];
                        cmma::load(&mut b0, sh_wq.slice(n_off, 2560usize), 20u32);
                        cmma::load(&mut b1, sh_wq.slice(n_off + 4usize, 2560usize), 20u32);

                        cmma::fill(&mut c_mat, 0i32);
                        cmma::execute(&a0, &b0, &c_mat, &c_mat);
                        cmma::execute(&a1, &b1, &c_mat, &c_mat);
                        cmma::store(
                            sh_c.slice_mut(sh_base, sh_base + 256usize),
                            &c_mat,
                            16u32,
                            MatrixLayout::RowMajor,
                        );
                        sync_plane();

                        let base = (m_tile * 4usize + n_tile) * 4usize;
                        acc[base] =
                            fma(f32::cast_from(sh_c[sh_base + lane]), xd0 * wd_n, acc[base]);
                        acc[base + 1usize] = fma(
                            f32::cast_from(sh_c[sh_base + lane + 64usize]),
                            xd1 * wd_n,
                            acc[base + 1usize],
                        );
                        acc[base + 2usize] = fma(
                            f32::cast_from(sh_c[sh_base + lane + 128usize]),
                            xd2 * wd_n,
                            acc[base + 2usize],
                        );
                        acc[base + 3usize] = fma(
                            f32::cast_from(sh_c[sh_base + lane + 192usize]),
                            xd3 * wd_n,
                            acc[base + 3usize],
                        );
                    }
                }
            }
            sync_cube();
            blk = next_blk;
        }
    }

    let out_base = split_id * batch_u * rows_u;
    #[unroll]
    for m_tile in 0..2usize {
        let m_row0 = b_off + m_tile * 16usize;
        #[unroll]
        for n_tile in 0..4usize {
            let n_row0 = r_off + n_tile * 16usize;
            let tile_base = (m_tile * 4usize + n_tile) * 4usize;
            #[unroll]
            for e in 0..4usize {
                let idx = lane + e * 64usize;
                let lm = idx / 16usize;
                let ln = idx % 16usize;
                let gm = b_base + m_row0 + lm;
                let gn = r_base + n_row0 + ln;
                if gm < batch_u && gn < rows_u {
                    out[out_base + gm * rows_u + gn] = acc[tile_base + e];
                }
            }
        }
    }
}

/// 64x64x32 Split-K `Q8_0 x Q8_1` `dp4a` GEMM (`CubeDim::new_1d(256)` = 16x16 threads x 4x4 outputs, 4.5 KiB LDS).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_q8_0_q8_1_dp4a_64x64_kernel(
    qs: &[u32],
    scales: &[f16],
    x_qs: &[u32],
    x_scales: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
) {
    let tid = UNIT_POS_X as usize;
    let ty = tid / 16usize;
    let tx = tid % 16usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;
    let b_base = (CUBE_POS_Y as usize) * 64usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let blocks_per_row = cols_u / 32usize;
    let x_words_per_row = blocks_per_row * 8usize;
    let qs_stride = qs_row_stride_u32 as usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let chunk = blocks_per_row.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < blocks_per_row, t_end_raw, blocks_per_row);

    let mut sh_xq = Shared::<[u32]>::new_slice(576usize);
    let mut sh_wq = Shared::<[u32]>::new_slice(576usize);
    let mut sh_xd = Shared::<[f32]>::new_slice(64usize);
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

    if t_start < t_end {
        for blk in t_start..t_end {
            let blk_w = blk * 8usize + kw_load;
            let gb0 = b_base + row_load;
            let gb1 = gb0 + 32usize;
            sh_xq[row_load * 9usize + kw_load] = if gb0 < batch_u {
                x_qs[gb0 * x_words_per_row + blk_w]
            } else {
                0u32
            };
            sh_xq[(row_load + 32usize) * 9usize + kw_load] = if gb1 < batch_u {
                x_qs[gb1 * x_words_per_row + blk_w]
            } else {
                0u32
            };
            let gr0 = r_base + row_load;
            let gr1 = gr0 + 32usize;
            sh_wq[row_load * 9usize + kw_load] = if gr0 < rows_u {
                qs[gr0 * qs_stride + blk_w]
            } else {
                0u32
            };
            sh_wq[(row_load + 32usize) * 9usize + kw_load] = if gr1 < rows_u {
                qs[gr1 * qs_stride + blk_w]
            } else {
                0u32
            };
            if tid < 64usize {
                let gb = b_base + tid;
                let gr = r_base + tid;
                sh_xd[tid] = if gb < batch_u {
                    x_scales[gb * blocks_per_row + blk]
                } else {
                    0.0f32
                };
                sh_wd[tid] = if gr < rows_u {
                    f32::cast_from(scales[gr * spr_f16 + blk])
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
            acc00 = fma(f32::cast_from(q00), dx0 * dw0, acc00);
            acc01 = fma(f32::cast_from(q01), dx0 * dw1, acc01);
            acc02 = fma(f32::cast_from(q02), dx0 * dw2, acc02);
            acc03 = fma(f32::cast_from(q03), dx0 * dw3, acc03);

            let dx1 = sh_xd[x_row0 + 1usize];
            acc10 = fma(f32::cast_from(q10), dx1 * dw0, acc10);
            acc11 = fma(f32::cast_from(q11), dx1 * dw1, acc11);
            acc12 = fma(f32::cast_from(q12), dx1 * dw2, acc12);
            acc13 = fma(f32::cast_from(q13), dx1 * dw3, acc13);

            let dx2 = sh_xd[x_row0 + 2usize];
            acc20 = fma(f32::cast_from(q20), dx2 * dw0, acc20);
            acc21 = fma(f32::cast_from(q21), dx2 * dw1, acc21);
            acc22 = fma(f32::cast_from(q22), dx2 * dw2, acc22);
            acc23 = fma(f32::cast_from(q23), dx2 * dw3, acc23);

            let dx3 = sh_xd[x_row0 + 3usize];
            acc30 = fma(f32::cast_from(q30), dx3 * dw0, acc30);
            acc31 = fma(f32::cast_from(q31), dx3 * dw1, acc31);
            acc32 = fma(f32::cast_from(q32), dx3 * dw2, acc32);
            acc33 = fma(f32::cast_from(q33), dx3 * dw3, acc33);
            sync_cube();
        }
    }

    let out_base = split_id * batch_u * rows_u;
    let gm0 = b_base + ty * 4usize;
    let gn0 = r_base + tx * 4usize;
    if gm0 < batch_u {
        let off = out_base + gm0 * rows_u + gn0;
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
        let off = out_base + (gm0 + 1usize) * rows_u + gn0;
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
        let off = out_base + (gm0 + 2usize) * rows_u + gn0;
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
        let off = out_base + (gm0 + 3usize) * rows_u + gn0;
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

pub(super) fn uma_cmma_128_enabled() -> bool {
    static OVERRIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        matches!(
            std::env::var("DUBU_CMMA_128")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("1") | Some("true") | Some("yes")
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_cmma_i8_gemm(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    x_already_quantized: bool,
) -> bool {
    if dev.supports_cmma_i8_i32
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
        && let (Some(xqs), Some(xsc)) = (x_q8_qs, x_q8_scales)
    {
        if !x_already_quantized {
            crate::gemv::quantize_f32_to_q8_1(dev, x, xqs, xsc, batch, cols);
        }
        let use_w64_bk64 = dev.profile.plane_dim == 64
            && dev.profile.max_shared_mem_bytes >= 32 * 1024
            && cols.is_multiple_of(64)
            && qs.len.is_multiple_of(4)
            && xqs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4);
        let use_128 =
            uma_cmma_128_enabled() && use_w64_bk64 && dev.max_units_per_cube >= 512 && batch >= 192;
        let tile_m = if use_128 { 128 } else { 64 };
        let m_tiles = batch.div_ceil(tile_m);
        let n_tiles = rows.div_ceil(128);
        let k_units = if use_w64_bk64 { cols / 64 } else { cols / 32 };
        let k_split = pick_gemm_ksplit(
            partial_scratch,
            m_tiles,
            n_tiles,
            k_units,
            batch,
            rows,
            cols,
        );
        let target = if k_split > 1 {
            partial_scratch.unwrap()
        } else {
            out
        };
        if use_128 {
            unsafe {
                gemm_q8_0_q8_1_cmma_i8_128x128_w64_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_tiles as u32, m_tiles as u32, k_split),
                    CubeDim::new_1d(512),
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    xqs.as_vec4_arg(),
                    xsc.as_arg(),
                    target.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    k_split,
                );
            }
        } else if use_w64_bk64 {
            unsafe {
                gemm_q8_0_q8_1_cmma_i8_64x128_w64_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_tiles as u32, m_tiles as u32, k_split),
                    CubeDim::new_1d(256),
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    xqs.as_vec4_arg(),
                    xsc.as_arg(),
                    target.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    k_split,
                );
            }
        } else {
            unsafe {
                gemm_q8_0_q8_1_cmma_i8_64x128_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_tiles as u32, m_tiles as u32, k_split),
                    CubeDim::new_1d(256),
                    qs.as_arg(),
                    scales.as_f16_arg(),
                    xqs.as_arg(),
                    xsc.as_arg(),
                    target.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    k_split,
                );
            }
        }
        dev.record_launch();
        if k_split > 1 {
            reduce_gemm_ksplit(dev, target, out, batch, rows, k_split);
        }
        true
    } else {
        false
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_dp4a_gemm(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    x_already_quantized: bool,
) -> bool {
    if dev.supports_native_dp4a
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
        && let (Some(xqs), Some(xsc)) = (x_q8_qs, x_q8_scales)
    {
        if !x_already_quantized {
            crate::gemv::quantize_f32_to_q8_1(dev, x, xqs, xsc, batch, cols);
        }
        let m_tiles = batch.div_ceil(64);
        let n_tiles = rows.div_ceil(64);
        let k_split = pick_gemm_ksplit(
            partial_scratch,
            m_tiles,
            n_tiles,
            cols / 32,
            batch,
            rows,
            cols,
        );
        let target = if k_split > 1 {
            partial_scratch.unwrap()
        } else {
            out
        };
        unsafe {
            gemm_q8_0_q8_1_dp4a_64x64_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_tiles as u32, m_tiles as u32, k_split),
                CubeDim::new_1d(256),
                qs.as_arg(),
                scales.as_f16_arg(),
                xqs.as_arg(),
                xsc.as_arg(),
                target.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                k_split,
            );
        }
        dev.record_launch();
        if k_split > 1 {
            reduce_gemm_ksplit(dev, target, out, batch, rows, k_split);
        }
        true
    } else {
        false
    }
}
