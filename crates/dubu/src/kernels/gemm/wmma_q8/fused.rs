use super::super::cmma_i8::*;
use super::super::*;
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::sign_extend_i8;
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

/// Wave32 FP16 WMMA fused HC Up-Collapse (`batch x hc_lr` Q8_1 -> `[hc, h, hc_lr]` Q8_0 -> sigmoid gate collapse -> `cur` F32 and/or Q8_1).
/// Grid: `(h / 32, batch.div_ceil(16), 1)`, `CubeDim::new_1d(128)` (`4` Wave32 warps, one stream `s in 0..4` per warp).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q8_0_wmma_hc_up_collapse_w32_kernel(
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
    let d_base = (CUBE_POS_X as usize) * 32usize;
    let b_base = (CUBE_POS_Y as usize) * 16usize;
    let batch_u = batch as usize;
    let hc_u = hc as usize;
    let h_u = h as usize;
    let cols_u = cols as usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let blocks_k = cols_u / 32usize;
    let out_blocks_h = h_u / 32usize;
    let blk_d = d_base / 32usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 40usize);
    let mut sh_w = Shared::<[f16]>::new_slice(128usize * 40usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);
    let mut sh_cur = Shared::<[f32]>::new_slice(16usize * 32usize);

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

    for bk in 0..blocks_k {
        if tid < 32usize {
            let xm = tid / 2usize;
            let xkv = tid % 2usize;
            let gm = b_base + xm;
            let sh_off = xm * 40usize + xkv * 16usize;
            if gm < batch_u {
                let xd = lo_q8_scales[gm * blocks_k + bk];
                let xq = lo_q8_qs[(gm * blocks_k + bk) * 2usize + xkv];
                #[unroll]
                for wi in 0..4usize {
                    let qw = xq.extract(wi);
                    #[unroll]
                    for c in 0..4usize {
                        let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                        sh_x[sh_off + wi * 4usize + c] = f16::cast_from(q_f * xd);
                    }
                }
            } else {
                let z = f16::new(0.0);
                #[unroll]
                for c in 0..16usize {
                    sh_x[sh_off + c] = z;
                }
            }
        }

        let r64 = tid / 2usize;
        let wkv = tid % 2usize;
        #[unroll]
        for pass in 0..2usize {
            let lr = pass * 64usize + r64;
            let s_w = lr / 32usize;
            let d_loc = lr % 32usize;
            let gr = s_w * h_u + d_base + d_loc;
            let wd = f32::cast_from(up_scales[gr * spr_f16 + bk]);
            let wq = up_qs[gr * vec4_w_stride + bk * 2usize + wkv];
            let sh_off = lr * 40usize + wkv * 16usize;
            #[unroll]
            for wi in 0..4usize {
                let qw = wq.extract(wi);
                #[unroll]
                for c in 0..4usize {
                    let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                    sh_w[sh_off + wi * 4usize + c] = f16::cast_from(q_f * wd);
                }
            }
        }
        sync_cube();

        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 40usize), 40u32);
            cmma::load(
                &mut b_mat,
                sh_w.slice((p * 32usize) * 40usize + k_off, 128usize * 40usize),
                40u32,
            );
            cmma::execute(&a_mat, &b_mat, &c0, &c0);
            cmma::load(
                &mut b_mat,
                sh_w.slice(
                    (p * 32usize + 16usize) * 40usize + k_off,
                    128usize * 40usize,
                ),
                40u32,
            );
            cmma::execute(&a_mat, &b_mat, &c1, &c1);
        }
        sync_cube();
    }

    let inv_hc = 1.0f32 / f32::cast_from(hc_u);

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c0,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();
    #[unroll]
    for e in 0..2usize {
        let idx = tid + e * 128usize;
        let t = idx / 16usize;
        let d16 = idx % 16usize;
        let gm = b_base + t;
        if gm < batch_u {
            let mut acc = 0.0f32;
            #[unroll]
            for s in 0..4usize {
                let g_v = sh_out[s * 256usize + idx];
                let sig = 1.0f32 / (1.0f32 + f32::exp(-g_v));
                acc = fma(xn[(gm * hc_u + s) * h_u + d_base + d16], sig, acc);
            }
            sh_cur[t * 32usize + d16] = acc * inv_hc;
        }
    }
    sync_cube();

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c1,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();
    #[unroll]
    for e in 0..2usize {
        let idx = tid + e * 128usize;
        let t = idx / 16usize;
        let d16 = idx % 16usize;
        let gm = b_base + t;
        if gm < batch_u {
            let mut acc = 0.0f32;
            #[unroll]
            for s in 0..4usize {
                let g_v = sh_out[s * 256usize + idx];
                let sig = 1.0f32 / (1.0f32 + f32::exp(-g_v));
                acc = fma(xn[(gm * hc_u + s) * h_u + d_base + 16usize + d16], sig, acc);
            }
            sh_cur[t * 32usize + 16usize + d16] = acc * inv_hc;
        }
    }
    sync_cube();

    if write_f32 {
        #[unroll]
        for e in 0..4usize {
            let idx = tid + e * 128usize;
            let t = idx / 32usize;
            let d32 = idx % 32usize;
            let gm = b_base + t;
            if gm < batch_u {
                cur[gm * h_u + d_base + d32] = sh_cur[idx];
            }
        }
    }
    if write_q8_1 {
        let qm = tid / 8usize;
        let ql = tid % 8usize;
        let gm = b_base + qm;
        if gm < batch_u {
            let base4 = qm * 32usize + ql * 4usize;
            let v0 = sh_cur[base4];
            let v1 = sh_cur[base4 + 1usize];
            let v2 = sh_cur[base4 + 2usize];
            let v3 = sh_cur[base4 + 3usize];
            let mut amax = f32::max(
                f32::max(f32::abs(v0), f32::abs(v1)),
                f32::max(f32::abs(v2), f32::abs(v3)),
            );
            amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));

            let out_blk = gm * out_blocks_h + blk_d;
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            if ql == 0usize {
                out_q8_scales[out_blk] = d;
            }
            let q0 = i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
            let q1 = i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));
            let q2 = i32::cast_from(f32::clamp(f32::round(v2 * inv_d), -127.0f32, 127.0f32));
            let q3 = i32::cast_from(f32::clamp(f32::round(v3 * inv_d), -127.0f32, 127.0f32));
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            out_q8_qs[out_blk * 8usize + ql] = packed;
        }
    }
}
#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_0_q8_1_hc_up_collapse_q8_1(
    dev: &Device,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    lo_q8_qs: &GpuBuffer,
    lo_q8_scales: &GpuBuffer,
    xn: &GpuBuffer,
    cur_opt: Option<&GpuBuffer>,
    out_q8_qs: Option<&GpuBuffer>,
    out_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    h: usize,
    hc_lr: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    let write_f32 = cur_opt.is_some();
    let write_q8_1 = out_q8_qs.is_some() && out_q8_scales.is_some();
    let cur = cur_opt.unwrap_or_else(|| out_q8_qs.expect("cur_opt or out_q8_qs required"));
    let qs_out = out_q8_qs.unwrap_or(cur);
    let sc_out = out_q8_scales.unwrap_or(cur);
    if dev.profile.plane_dim == 32 && dev.supports_cmma_f16_f32 && hc == 4 {
        assert!(
            h.is_multiple_of(32) && hc_lr.is_multiple_of(32),
            "gemm_q8_0_q8_1_hc_up_collapse_q8_1 Wave32 WMMA requires h%32==0 and hc_lr%32==0"
        );
        let n_tiles = (h / 32) as u32;
        let m_tiles = batch.div_ceil(16) as u32;
        unsafe {
            gemm_q8_0_wmma_hc_up_collapse_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_tiles, m_tiles, 1),
                CubeDim::new_1d(128),
                up_qs.as_vec4_arg(),
                up_scales.as_f16_arg(),
                lo_q8_qs.as_vec4_arg(),
                lo_q8_scales.as_arg(),
                xn.as_arg(),
                cur.as_arg(),
                qs_out.as_arg(),
                sc_out.as_arg(),
                batch as u32,
                hc as u32,
                h as u32,
                hc_lr as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                write_f32,
                write_q8_1,
            );
        }
        dev.record_launch();
        return;
    }
    assert!(
        h.is_multiple_of(128) && hc_lr.is_multiple_of(64),
        "gemm_q8_0_q8_1_hc_up_collapse_q8_1 requires h%128==0 and hc_lr%64==0"
    );
    let n_tiles = (h / 128) as u32;
    let m_tiles = batch.div_ceil(64) as u32;
    unsafe {
        gemm_q8_0_q8_1_cmma_i8_hc_up_collapse_w64_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_tiles, m_tiles, 1),
            CubeDim::new_1d(256),
            up_qs.as_vec4_arg(),
            up_scales.as_f16_arg(),
            lo_q8_qs.as_vec4_arg(),
            lo_q8_scales.as_arg(),
            xn.as_arg(),
            cur.as_arg(),
            qs_out.as_arg(),
            sc_out.as_arg(),
            batch as u32,
            hc as u32,
            h as u32,
            hc_lr as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            write_f32,
            write_q8_1,
        );
    }
    dev.record_launch();
}
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(crate) fn gemm_q8_0_gate_up_swiglu_wmma_w32_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    x_scale: f32,
    inv_x_scale: f32,
    #[comptime] fuse_fwht: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 64usize;

    // 31,744 B total LDS (<= 32 KiB -> 2 WGs/CU on RDNA 3.5, safe on Adreno/Metal).
    let mut sh_x = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_w = Shared::<[f16]>::new_slice(9216usize);
    let mut sh_out = Shared::<[f32]>::new_slice(1024usize);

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

    let x_kv = tid % 16usize;
    let x_r0 = tid / 16usize;
    let scale_vec = Vector::new(x_scale);
    let w_kv = tid % 4usize;
    let w_r0 = tid / 4usize;
    let gr = r_base + w_r0;
    let row_valid = gr < rows_u;
    let sh_g_off = w_r0 * 72usize + w_kv * 16usize;
    let sh_u_off = (64usize + w_r0) * 72usize + w_kv * 16usize;

    for blk in 0..k_tiles {
        #[unroll]
        for pass in 0..4usize {
            let m = pass * 16usize + x_r0;
            let gb = b_base + m;
            let xv = if gb < batch_u {
                x[gb * vec4_cols + blk * 16usize + x_kv] * scale_vec
            } else {
                Vector::new(0.0f32)
            };
            let sh_off = m * 72usize + x_kv * 4usize;
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_off + c] = f16::cast_from(xv.extract(c));
            }
        }

        let blk2 = blk * 2usize + (w_kv / 2usize);
        let dg = if row_valid {
            f32::cast_from(g_scales[gr * spr_f16 + blk2])
        } else {
            0.0f32
        };
        let qg = if row_valid {
            g_qs[gr * vec4_w_stride + blk * 4usize + w_kv]
        } else {
            Vector::new(0u32)
        };
        #[unroll]
        for wi in 0..4usize {
            let qw = qg.extract(wi);
            #[unroll]
            for c in 0..4usize {
                let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                sh_w[sh_g_off + wi * 4usize + c] = f16::cast_from(q_f * dg);
            }
        }

        let du = if row_valid {
            f32::cast_from(u_scales[gr * spr_f16 + blk2])
        } else {
            0.0f32
        };
        let qu = if row_valid {
            u_qs[gr * vec4_w_stride + blk * 4usize + w_kv]
        } else {
            Vector::new(0u32)
        };
        #[unroll]
        for wi in 0..4usize {
            let qw = qu.extract(wi);
            #[unroll]
            for c in 0..4usize {
                let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                sh_w[sh_u_off + wi * 4usize + c] = f16::cast_from(q_f * du);
            }
        }
        sync_cube();

        let x_m0 = (wm * 32usize) * 72usize;
        let x_m1 = (wm * 32usize + 16usize) * 72usize;
        let w_g = (wn * 16usize) * 72usize;
        let w_u = (64usize + wn * 16usize) * 72usize;
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a0, sh_x.slice(x_m0 + k_off, 4608usize), 72u32);
            cmma::load(&mut a1, sh_x.slice(x_m1 + k_off, 4608usize), 72u32);
            cmma::load(&mut b_g, sh_w.slice(w_g + k_off, 9216usize), 72u32);
            cmma::load(&mut b_u, sh_w.slice(w_u + k_off, 9216usize), 72u32);
            cmma::execute(&a0, &b_g, &g0, &g0);
            cmma::execute(&a1, &b_g, &g1, &g1);
            cmma::execute(&a0, &b_u, &u0, &u0);
            cmma::execute(&a1, &b_u, &u1, &u1);
        }
        sync_cube();
    }

    store_gate_up_swiglu_16x64(
        &mut sh_out,
        out,
        &g0,
        &u0,
        p,
        wm,
        wn,
        lane,
        0usize,
        b_base,
        r_base,
        batch_u,
        rows_u,
        inv_x_scale,
        fuse_fwht,
    );
    store_gate_up_swiglu_16x64(
        &mut sh_out,
        out,
        &g1,
        &u1,
        p,
        wm,
        wn,
        lane,
        0usize,
        b_base + 16usize,
        r_base,
        batch_u,
        rows_u,
        inv_x_scale,
        fuse_fwht,
    );
    store_gate_up_swiglu_16x64(
        &mut sh_out,
        out,
        &g0,
        &u0,
        p,
        wm,
        wn,
        lane,
        1usize,
        b_base + 32usize,
        r_base,
        batch_u,
        rows_u,
        inv_x_scale,
        fuse_fwht,
    );
    store_gate_up_swiglu_16x64(
        &mut sh_out,
        out,
        &g1,
        &u1,
        p,
        wm,
        wn,
        lane,
        1usize,
        b_base + 48usize,
        r_base,
        batch_u,
        rows_u,
        inv_x_scale,
        fuse_fwht,
    );
}
/// Zero-bank-conflict `128x64x32` (`stride=36`, `26,624 B` LDS -> 2 WGs/CU, `1.333` exec/load)
/// fused `gate + up + SwiGLU (+ optional FWHT)` WMMA kernel for `Q8_0` SoA.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(crate) fn gemm_q8_0_gate_up_swiglu_wmma_128x64_w32_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    x_scale: f32,
    inv_x_scale: f32,
    #[comptime] fuse_fwht: bool,
    #[comptime] stride: usize,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 128usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 32usize;

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(128usize * stride));
    let mut sh_w = Shared::<[f16]>::new_slice(comptime!(128usize * stride));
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
    let scale_vec = Vector::new(x_scale);
    let w_kv = tid % 2usize;
    let w_r0 = tid / 2usize;
    let is_up = w_r0 >= 64usize;
    let gr = r_base + (w_r0 % 64usize);
    let row_valid = gr < rows_u;
    let sh_w_off = w_r0 * stride + w_kv * 16usize;

    for blk in 0..k_tiles {
        #[unroll]
        for pass in 0..4usize {
            let m = pass * 32usize + x_r0;
            let gb = b_base + m;
            let xv = if gb < batch_u {
                x[gb * vec4_cols + blk * 8usize + x_kv] * scale_vec
            } else {
                Vector::new(0.0f32)
            };
            let sh_off = m * stride + x_kv * 4usize;
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_off + c] = f16::cast_from(xv.extract(c));
            }
        }

        let d = if row_valid {
            f32::cast_from(if is_up {
                u_scales[gr * spr_f16 + blk]
            } else {
                g_scales[gr * spr_f16 + blk]
            })
        } else {
            0.0f32
        };
        let qv = if row_valid {
            if is_up {
                u_qs[gr * vec4_w_stride + blk * 2usize + w_kv]
            } else {
                g_qs[gr * vec4_w_stride + blk * 2usize + w_kv]
            }
        } else {
            Vector::new(0u32)
        };
        #[unroll]
        for wi in 0..4usize {
            let qw = qv.extract(wi);
            #[unroll]
            for c in 0..4usize {
                let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                sh_w[sh_w_off + wi * 4usize + c] = f16::cast_from(q_f * d);
            }
        }
        sync_cube();

        let x_m0 = (wm * 32usize) * stride;
        let x_m1 = (wm * 32usize + 16usize) * stride;
        let wg0 = (wn * 32usize) * stride;
        let wg1 = (wn * 32usize + 16usize) * stride;
        let wu0 = (64usize + wn * 32usize) * stride;
        let wu1 = (64usize + wn * 32usize + 16usize) * stride;
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice(x_m0 + k_off, comptime!(128usize * stride)),
                stride as u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice(x_m1 + k_off, comptime!(128usize * stride)),
                stride as u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice(wg0 + k_off, comptime!(128usize * stride)),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &g00, &g00);
            cmma::execute(&a1, &b_mat, &g10, &g10);
            cmma::load(
                &mut b_mat,
                sh_w.slice(wg1 + k_off, comptime!(128usize * stride)),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &g01, &g01);
            cmma::execute(&a1, &b_mat, &g11, &g11);
            cmma::load(
                &mut b_mat,
                sh_w.slice(wu0 + k_off, comptime!(128usize * stride)),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &u00, &u00);
            cmma::execute(&a1, &b_mat, &u10, &u10);
            cmma::load(
                &mut b_mat,
                sh_w.slice(wu1 + k_off, comptime!(128usize * stride)),
                stride as u32,
            );
            cmma::execute(&a0, &b_mat, &u01, &u01);
            cmma::execute(&a1, &b_mat, &u11, &u11);
        }
        sync_cube();
    }

    if fuse_fwht {
        #[unroll]
        for wm_t in 0..4usize {
            store_gate_up_swiglu_128x64_fwht_strip(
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
                b_base + wm_t * 32usize,
                r_base,
                batch_u,
                rows_u,
                inv_x_scale,
            );
            store_gate_up_swiglu_128x64_fwht_strip(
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
                b_base + wm_t * 32usize + 16usize,
                r_base,
                batch_u,
                rows_u,
                inv_x_scale,
            );
        }
    } else {
        let bw = b_base + wm * 32usize;
        let rw = r_base + wn * 32usize;
        store_gate_up_swiglu_128x64_direct(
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
            inv_x_scale,
        );
        store_gate_up_swiglu_128x64_direct(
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
            inv_x_scale,
        );
        store_gate_up_swiglu_128x64_direct(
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
            inv_x_scale,
        );
        store_gate_up_swiglu_128x64_direct(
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
            inv_x_scale,
        );
    }
}
#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_0_gate_up_swiglu_wmma(
    dev: &Device,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    fuse_fwht: bool,
) -> bool {
    if batch < 16
        || rows == 0
        || !dev.supports_cmma_f16_f32
        || dev.profile.plane_dim != 32
        || dev.plane_size_min < 32
        || !cols.is_multiple_of(32)
        || !g_qs.len.is_multiple_of(4)
        || !u_qs.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
        || !qs_row_stride_u32.is_multiple_of(4)
        || (fuse_fwht && !rows.is_multiple_of(64))
    {
        return false;
    }
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if !fuse_fwht
        && batch >= 32
        && crate::kernels::hiprtc::try_gemm_q8_0_soa_gate_up_act_i8_from_f32(
            dev,
            g_qs,
            g_scales,
            u_qs,
            u_scales,
            x,
            out,
            batch,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
            0,
        )
    {
        return true;
    }
    let (x_scale, inv_x_scale) = if cols > 16384 {
        (1.0f32 / 32.0f32, 32.0f32)
    } else {
        (1.0f32, 1.0f32)
    };
    let n_tiles = rows.div_ceil(64) as u32;
    // `dev.wmma_f16_stride(32)` yields 16B-aligned `40` halves (80 B, 28 KiB total shmem) on CUDA
    // and `36` halves on HIP/Vulkan, so `128x64` is safe across all Wave32 WMMA backends.
    if batch >= 128 {
        let m_tiles = batch.div_ceil(128) as u32;
        unsafe {
            gemm_q8_0_gate_up_swiglu_wmma_128x64_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_tiles, m_tiles, 1),
                CubeDim::new_1d(256),
                g_qs.as_vec4_arg(),
                g_scales.as_f16_arg(),
                u_qs.as_vec4_arg(),
                u_scales.as_f16_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                x_scale,
                inv_x_scale,
                fuse_fwht,
                dev.wmma_f16_stride(32),
            );
        }
        dev.record_launch();
        return true;
    }
    if !cols.is_multiple_of(64) {
        return false;
    }
    let m_tiles = batch.div_ceil(64) as u32;
    unsafe {
        gemm_q8_0_gate_up_swiglu_wmma_w32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_tiles, m_tiles, 1),
            CubeDim::new_1d(256),
            g_qs.as_vec4_arg(),
            g_scales.as_f16_arg(),
            u_qs.as_vec4_arg(),
            u_scales.as_f16_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            x_scale,
            inv_x_scale,
            fuse_fwht,
        );
    }
    dev.record_launch();
    true
}
