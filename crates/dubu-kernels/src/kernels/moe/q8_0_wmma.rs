use super::router::*;
use super::rq_wmma::*;
use super::uprog24_wmma::*;

use super::*;
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

mod dispatch;
/// Wave32 FP16 WMMA (`16x16x16`, `BK=64`) Grouped MoE Gate + Up + SwiGLU emitting `Q8_1` activations (`h % 64 == 0`, ~17.3 KiB LDS).
mod soa_tile16;
pub use dispatch::moe_forward_q8_0_soa_grouped_wmma;
pub use dispatch::moe_stage1_q8_0_soa_grouped_wmma;
pub use dispatch::moe_stage2_q8_0_soa_grouped_wmma;
pub(super) use soa_tile16::moe_down_q8_0_soa_wmma_tile16_k128_w256_kernel;
pub(super) use soa_tile16::moe_stage1_q8_0_soa_wmma_tile16_k128_w256_kernel;

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_grouped_gate_up_swiglu_wmma_bk64_f16_w32_kernel(
    gate_qs: &[Vector<u32, Const<4>>],
    gate_scales: &[f16],
    up_qs: &[Vector<u32, Const<4>>],
    up_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    sorted_tok: &[u32],
    expert_offsets: &[u32],
    grouped_act_qs: &mut [u32],
    grouped_act_scales: &mut [f32],
    d_ff: u32,
    h: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    situ_beta: f32,
    situ_linear_beta: f32,
    #[comptime] act_kind: u32,
) {
    let blk = CUBE_POS_X as usize;
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let d_ff_u = d_ff as usize;
    let h_u = h as usize;
    let blocks_h = h_u / 32usize;
    let k_tiles = h_u / 64usize;
    let blocks_ff = d_ff_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let exp_row_base = ex * d_ff_u + blk * 32usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 72usize);
    let mut sh_g = Shared::<[f16]>::new_slice(32usize * 72usize);
    let mut sh_u = Shared::<[f16]>::new_slice(32usize * 72usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);
    let mut sh_act = Shared::<[f32]>::new_slice(16usize * 32usize);
    let mut sh_tok = Shared::<[u32]>::new_slice(16usize);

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

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 16usize { 16usize } else { rem };
        if tid < cnt {
            sh_tok[tid] = sorted_tok[m_base + tid];
        }
        sync_cube();

        let c_mat = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );

        let is_up = tid >= 64usize;
        let w_loc = tid % 64usize;
        let wr = w_loc / 2usize;
        let wkv = w_loc % 2usize;
        let gr = exp_row_base + wr;

        for kt in 0..k_tiles {
            #[unroll]
            for sub in 0..2usize {
                let bk = kt * 2usize + sub;
                if tid < 32usize {
                    let xm = tid / 2usize;
                    let xkv = tid % 2usize;
                    let sh_off = xm * 72usize + sub * 32usize + xkv * 16usize;
                    if xm < cnt {
                        let tok = sh_tok[xm] as usize;
                        let xd = x_scales[tok * blocks_h + bk];
                        let xq = x_qs[(tok * blocks_h + bk) * 2usize + xkv];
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

                let w_sh_off = wr * 72usize + sub * 32usize + wkv * 16usize;
                if is_up {
                    let wq = up_qs[gr * vec4s_stride + bk * 2usize + wkv];
                    let wd = f32::cast_from(up_scales[gr * spr_f16 + bk]);
                    #[unroll]
                    for wi in 0..4usize {
                        let qw = wq.extract(wi);
                        #[unroll]
                        for c in 0..4usize {
                            let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                            sh_u[w_sh_off + wi * 4usize + c] = f16::cast_from(q_f * wd);
                        }
                    }
                } else {
                    let wq = gate_qs[gr * vec4s_stride + bk * 2usize + wkv];
                    let wd = f32::cast_from(gate_scales[gr * spr_f16 + bk]);
                    #[unroll]
                    for wi in 0..4usize {
                        let qw = wq.extract(wi);
                        #[unroll]
                        for c in 0..4usize {
                            let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                            sh_g[w_sh_off + wi * 4usize + c] = f16::cast_from(q_f * wd);
                        }
                    }
                }
            }
            sync_cube();

            let r_tile = (p % 2usize) * 16usize;
            #[unroll]
            for k_sub in 0..4usize {
                let k_off = k_sub * 16usize;
                cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 72usize), 72u32);
                if p < 2usize {
                    cmma::load(
                        &mut b_mat,
                        sh_g.slice(r_tile * 72usize + k_off, 32usize * 72usize),
                        72u32,
                    );
                } else {
                    cmma::load(
                        &mut b_mat,
                        sh_u.slice(r_tile * 72usize + k_off, 32usize * 72usize),
                        72u32,
                    );
                }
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

        #[unroll]
        for e in 0..4usize {
            let idx = tid + e * 128usize;
            let m = idx / 32usize;
            let col = idx % 32usize;
            let tile = col / 16usize;
            let cit = col % 16usize;
            let gv = sh_out[tile * 256usize + m * 16usize + cit];
            let uv = sh_out[(2usize + tile) * 256usize + m * 16usize + cit];
            sh_act[idx] = moe_act_val(gv, uv, situ_beta, situ_linear_beta, act_kind);
        }
        sync_cube();

        let qm = tid / 8usize;
        let ql = tid % 8usize;
        if qm < cnt {
            let base4 = qm * 32usize + ql * 4usize;
            let v0 = sh_act[base4];
            let v1 = sh_act[base4 + 1usize];
            let v2 = sh_act[base4 + 2usize];
            let v3 = sh_act[base4 + 3usize];
            let mut amax = f32::max(
                f32::max(f32::abs(v0), f32::abs(v1)),
                f32::max(f32::abs(v2), f32::abs(v3)),
            );
            amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));

            let out_blk = (m_base + qm) * blocks_ff + blk;
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            if ql == 0usize {
                grouped_act_scales[out_blk] = d;
            }
            let q0 = i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
            let q1 = i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));
            let q2 = i32::cast_from(f32::clamp(f32::round(v2 * inv_d), -127.0f32, 127.0f32));
            let q3 = i32::cast_from(f32::clamp(f32::round(v3 * inv_d), -127.0f32, 127.0f32));
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            grouped_act_qs[out_blk * 8usize + ql] = packed;
        }
        sync_cube();
        m_base += 16usize;
    }
}

/// Wave32 FP16 WMMA (`16x16x16`, `BK=64`) Grouped MoE Down projection (`d_ff % 64 == 0`, ~15.2 KiB LDS).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_grouped_down_wmma_bk64_f16_w32_kernel(
    down_qs: &[Vector<u32, Const<4>>],
    down_scales: &[f16],
    grouped_act_qs: &[Vector<u32, Const<4>>],
    grouped_act_scales: &[f32],
    expert_offsets: &[u32],
    sorted_w: &[f32],
    grouped_out: &mut [f32],
    h: u32,
    d_ff: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
) {
    let tile_y = CUBE_POS_X as usize;
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let h_u = h as usize;
    let blocks_ff = (d_ff as usize) / 32usize;
    let k_tiles = (d_ff as usize) / 64usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let exp_row_base = ex * h_u + tile_y * 64usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 72usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 72usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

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

    let wr = tid / 2usize;
    let wkv = tid % 2usize;
    let gr = exp_row_base + wr;

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 16usize { 16usize } else { rem };

        let c_mat = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );

        for kt in 0..k_tiles {
            #[unroll]
            for sub in 0..2usize {
                let bk = kt * 2usize + sub;
                if tid < 32usize {
                    let xm = tid / 2usize;
                    let xkv = tid % 2usize;
                    let sh_off = xm * 72usize + sub * 32usize + xkv * 16usize;
                    if xm < cnt {
                        let slot = m_base + xm;
                        let xd = grouped_act_scales[slot * blocks_ff + bk];
                        let xq = grouped_act_qs[(slot * blocks_ff + bk) * 2usize + xkv];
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

                let wd = f32::cast_from(down_scales[gr * spr_f16 + bk]);
                let wq = down_qs[gr * vec4s_stride + bk * 2usize + wkv];
                let w_sh_off = wr * 72usize + sub * 32usize + wkv * 16usize;
                #[unroll]
                for wi in 0..4usize {
                    let qw = wq.extract(wi);
                    #[unroll]
                    for c in 0..4usize {
                        let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                        sh_w[w_sh_off + wi * 4usize + c] = f16::cast_from(q_f * wd);
                    }
                }
            }
            sync_cube();

            let r_tile = p * 16usize;
            #[unroll]
            for k_sub in 0..4usize {
                let k_off = k_sub * 16usize;
                cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 72usize), 72u32);
                cmma::load(
                    &mut b_mat,
                    sh_w.slice(r_tile * 72usize + k_off, 64usize * 72usize),
                    72u32,
                );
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

        #[unroll]
        for e in 0..8usize {
            let idx = tid + e * 128usize;
            let tm = idx / 64usize;
            let tr = idx % 64usize;
            if tm < cnt {
                let warp = tr / 16usize;
                let col = tr % 16usize;
                let sw = sorted_w[m_base + tm];
                grouped_out[(m_base + tm) * h_u + tile_y * 64usize + tr] =
                    sh_out[warp * 256usize + tm * 16usize + col] * sw;
            }
        }
        sync_cube();
        m_base += 16usize;
    }
}

/// Wave32 FP16 WMMA (`16x16x16`) Grouped MoE Gate + Up + SwiGLU emitting quantized `Q8_1` activations.
/// Grid: `(d_ff / 32, n_experts, 1)`, `CubeDim::new_1d(128)` (`4` Wave32 warps: 0..1=Gate, 2..3=Up).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_grouped_gate_up_swiglu_wmma_f16_w32_kernel(
    gate_qs: &[Vector<u32, Const<4>>],
    gate_scales: &[f16],
    up_qs: &[Vector<u32, Const<4>>],
    up_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    sorted_tok: &[u32],
    expert_offsets: &[u32],
    grouped_act_qs: &mut [u32],
    grouped_act_scales: &mut [f32],
    d_ff: u32,
    h: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    situ_beta: f32,
    situ_linear_beta: f32,
    #[comptime] act_kind: u32,
) {
    let blk = CUBE_POS_X as usize;
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let d_ff_u = d_ff as usize;
    let h_u = h as usize;
    let blocks_h = h_u / 32usize;
    let blocks_ff = d_ff_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let exp_row_base = ex * d_ff_u + blk * 32usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 40usize);
    let mut sh_g = Shared::<[f16]>::new_slice(32usize * 40usize);
    let mut sh_u = Shared::<[f16]>::new_slice(32usize * 40usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);
    let mut sh_act = Shared::<[f32]>::new_slice(16usize * 32usize);
    let mut sh_tok = Shared::<[u32]>::new_slice(16usize);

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

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 16usize { 16usize } else { rem };
        if tid < cnt {
            sh_tok[tid] = sorted_tok[m_base + tid];
        }
        sync_cube();

        let c_mat = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );

        for bk in 0..blocks_h {
            if tid < 32usize {
                let xm = tid / 2usize;
                let xkv = tid % 2usize;
                let sh_off = xm * 40usize + xkv * 16usize;
                if xm < cnt {
                    let tok = sh_tok[xm] as usize;
                    let xd = x_scales[tok * blocks_h + bk];
                    let xq = x_qs[(tok * blocks_h + bk) * 2usize + xkv];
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

            let is_up = tid >= 64usize;
            let w_loc = tid % 64usize;
            let wr = w_loc / 2usize;
            let wkv = w_loc % 2usize;
            let gr = exp_row_base + wr;
            let w_sh_off = wr * 40usize + wkv * 16usize;
            if is_up {
                let wq = up_qs[gr * vec4s_stride + bk * 2usize + wkv];
                let wd = f32::cast_from(up_scales[gr * spr_f16 + bk]);
                #[unroll]
                for wi in 0..4usize {
                    let qw = wq.extract(wi);
                    #[unroll]
                    for c in 0..4usize {
                        let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                        sh_u[w_sh_off + wi * 4usize + c] = f16::cast_from(q_f * wd);
                    }
                }
            } else {
                let wq = gate_qs[gr * vec4s_stride + bk * 2usize + wkv];
                let wd = f32::cast_from(gate_scales[gr * spr_f16 + bk]);
                #[unroll]
                for wi in 0..4usize {
                    let qw = wq.extract(wi);
                    #[unroll]
                    for c in 0..4usize {
                        let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                        sh_g[w_sh_off + wi * 4usize + c] = f16::cast_from(q_f * wd);
                    }
                }
            }
            sync_cube();

            let r_tile = (p % 2usize) * 16usize;
            #[unroll]
            for k_sub in 0..2usize {
                let k_off = k_sub * 16usize;
                cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 40usize), 40u32);
                if p < 2usize {
                    cmma::load(
                        &mut b_mat,
                        sh_g.slice(r_tile * 40usize + k_off, 32usize * 40usize),
                        40u32,
                    );
                } else {
                    cmma::load(
                        &mut b_mat,
                        sh_u.slice(r_tile * 40usize + k_off, 32usize * 40usize),
                        40u32,
                    );
                }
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

        #[unroll]
        for e in 0..4usize {
            let idx = tid + e * 128usize;
            let m = idx / 32usize;
            let col = idx % 32usize;
            let tile = col / 16usize;
            let cit = col % 16usize;
            let gv = sh_out[tile * 256usize + m * 16usize + cit];
            let uv = sh_out[(2usize + tile) * 256usize + m * 16usize + cit];
            sh_act[idx] = moe_act_val(gv, uv, situ_beta, situ_linear_beta, act_kind);
        }
        sync_cube();

        let qm = tid / 8usize;
        let ql = tid % 8usize;
        if qm < cnt {
            let base4 = qm * 32usize + ql * 4usize;
            let v0 = sh_act[base4];
            let v1 = sh_act[base4 + 1usize];
            let v2 = sh_act[base4 + 2usize];
            let v3 = sh_act[base4 + 3usize];
            let mut amax = f32::max(
                f32::max(f32::abs(v0), f32::abs(v1)),
                f32::max(f32::abs(v2), f32::abs(v3)),
            );
            amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));

            let out_blk = (m_base + qm) * blocks_ff + blk;
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            if ql == 0usize {
                grouped_act_scales[out_blk] = d;
            }
            let q0 = i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
            let q1 = i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));
            let q2 = i32::cast_from(f32::clamp(f32::round(v2 * inv_d), -127.0f32, 127.0f32));
            let q3 = i32::cast_from(f32::clamp(f32::round(v3 * inv_d), -127.0f32, 127.0f32));
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            grouped_act_qs[out_blk * 8usize + ql] = packed;
        }
        sync_cube();
        m_base += 16usize;
    }
}

/// Wave32 FP16 WMMA (`16x16x16`) Grouped MoE Down projection + router-weight scaling.
/// Grid: `(h / 64, n_experts, 1)`, `CubeDim::new_1d(128)` (`4` Wave32 warps).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_grouped_down_wmma_f16_w32_kernel(
    down_qs: &[Vector<u32, Const<4>>],
    down_scales: &[f16],
    grouped_act_qs: &[Vector<u32, Const<4>>],
    grouped_act_scales: &[f32],
    expert_offsets: &[u32],
    sorted_w: &[f32],
    grouped_out: &mut [f32],
    h: u32,
    d_ff: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
) {
    let tile_y = CUBE_POS_X as usize;
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let h_u = h as usize;
    let blocks_ff = (d_ff as usize) / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let exp_row_base = ex * h_u + tile_y * 64usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 40usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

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

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 16usize { 16usize } else { rem };

        let c_mat = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );

        for bk in 0..blocks_ff {
            if tid < 32usize {
                let xm = tid / 2usize;
                let xkv = tid % 2usize;
                let sh_off = xm * 40usize + xkv * 16usize;
                if xm < cnt {
                    let slot = m_base + xm;
                    let xd = grouped_act_scales[slot * blocks_ff + bk];
                    let xq = grouped_act_qs[(slot * blocks_ff + bk) * 2usize + xkv];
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

            let wr = tid / 2usize;
            let wkv = tid % 2usize;
            let gr = exp_row_base + wr;
            let wd = f32::cast_from(down_scales[gr * spr_f16 + bk]);
            let wq = down_qs[gr * vec4s_stride + bk * 2usize + wkv];
            let w_sh_off = wr * 40usize + wkv * 16usize;
            #[unroll]
            for wi in 0..4usize {
                let qw = wq.extract(wi);
                #[unroll]
                for c in 0..4usize {
                    let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                    sh_w[w_sh_off + wi * 4usize + c] = f16::cast_from(q_f * wd);
                }
            }
            sync_cube();

            let r_tile = p * 16usize;
            #[unroll]
            for k_sub in 0..2usize {
                let k_off = k_sub * 16usize;
                cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 40usize), 40u32);
                cmma::load(
                    &mut b_mat,
                    sh_w.slice(r_tile * 40usize + k_off, 64usize * 40usize),
                    40u32,
                );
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

        #[unroll]
        for e in 0..8usize {
            let idx = tid + e * 128usize;
            let tm = idx / 64usize;
            let tr = idx % 64usize;
            if tm < cnt {
                let warp = tr / 16usize;
                let col = tr % 16usize;
                let sw = sorted_w[m_base + tm];
                grouped_out[(m_base + tm) * h_u + tile_y * 64usize + tr] =
                    sh_out[warp * 256usize + tm * 16usize + col] * sw;
            }
        }
        sync_cube();
        m_base += 16usize;
    }
}
