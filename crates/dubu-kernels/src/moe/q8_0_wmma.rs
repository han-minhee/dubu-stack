#[allow(unused_imports)]
use super::blocksum::*;
#[allow(unused_imports)]
use super::ggml_raw::*;
#[allow(unused_imports)]
use super::q8_0_direct::*;
#[allow(unused_imports)]
use super::q8_0_grouped::*;
#[allow(unused_imports)]
use super::router::*;
#[allow(unused_imports)]
use super::rowquad::*;
#[allow(unused_imports)]
use super::rq_wmma::*;
#[allow(unused_imports)]
use super::uprog24_dp4a::*;
#[allow(unused_imports)]
use super::uprog24_vec::*;
#[allow(unused_imports)]
use super::uprog24_wmma::*;

#[allow(unused_imports)]
use super::blocksum::*;
#[allow(unused_imports)]
use super::ggml_raw::*;
#[allow(unused_imports)]
use super::router::*;
#[allow(unused_imports)]
use super::rowquad::*;
#[allow(unused_imports)]
use super::rq_wmma::*;
#[allow(unused_imports)]
use super::uprog24_dp4a::*;
#[allow(unused_imports)]
use super::uprog24_vec::*;
#[allow(unused_imports)]
use super::uprog24_wmma::*;
#[allow(unused_imports)]
use super::*;
#[allow(unused_imports)]
use super::*;
use crate::backend::{GpuBuffer, UmaDevice};
use crate::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

/// Wave32 FP16 WMMA (`16x16x16`, `BK=64`) Grouped MoE Gate + Up + SwiGLU emitting `Q8_1` activations (`h % 64 == 0`, ~17.3 KiB LDS).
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
                        let z = f16::new(0.0f32);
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
                        let z = f16::new(0.0f32);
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
                    let z = f16::new(0.0f32);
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
                    let z = f16::new(0.0f32);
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

#[cube]
pub(super) fn dequant_q8_0_soa_row32_f16(
    qs: &[Vector<u32, Const<4>>],
    scales: &[u32],
    sh_w: &mut Shared<[f16]>,
    row_valid: bool,
    exp_row: usize,
    vec4s_stride: usize,
    sc_stride: usize,
    blk_idx: usize,
    w_off: usize,
) {
    if row_valid {
        let p = exp_row * vec4s_stride + blk_idx * 2usize;
        let q_lo = qs[p];
        let q_hi = qs[p + 1usize];
        let sw = scales[exp_row * sc_stride + (blk_idx / 2usize)];
        let d = select(
            (blk_idx & 1usize) != 0usize,
            unpack_f16_hi(sw),
            unpack_f16_lo(sw),
        );
        #[unroll]
        for w in 0..4usize {
            let w0 = q_lo.extract(w);
            let w1 = q_hi.extract(w);
            let o0 = w_off + w * 4usize;
            let o1 = w_off + 16usize + w * 4usize;
            sh_w[o0] = f16::cast_from(d * sign_extend_i8(w0));
            sh_w[o0 + 1usize] = f16::cast_from(d * sign_extend_i8(w0 >> 8u32));
            sh_w[o0 + 2usize] = f16::cast_from(d * sign_extend_i8(w0 >> 16u32));
            sh_w[o0 + 3usize] = f16::cast_from(d * sign_extend_i8(w0 >> 24u32));
            sh_w[o1] = f16::cast_from(d * sign_extend_i8(w1));
            sh_w[o1 + 1usize] = f16::cast_from(d * sign_extend_i8(w1 >> 8u32));
            sh_w[o1 + 2usize] = f16::cast_from(d * sign_extend_i8(w1 >> 16u32));
            sh_w[o1 + 3usize] = f16::cast_from(d * sign_extend_i8(w1 >> 24u32));
        }
    } else {
        let z = f16::new(0.0f32);
        #[unroll]
        for i in 0..32usize {
            sh_w[w_off + i] = z;
        }
    }
}

/// 16-wave/CU (`29,312 B` LDS -> 2 WGs/CU) `M16 x N64 x K128` Split-K2 hardware WMMA Stage 1
/// for `Q8_0SoA` MoE. Supports gated (`act_kind != 4`) and ungated (`act_kind == 4`, reads `up_*` only)
/// activations plus optional in-register `FWHT_32` fusion (`fuse_fwht = true`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_stage1_q8_0_soa_wmma_tile16_k128_w256_kernel(
    gate_qs: &[Vector<u32, Const<4>>],
    gate_sc: &[u32],
    up_qs: &[Vector<u32, Const<4>>],
    up_sc: &[u32],
    x: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    tile_count: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
    #[comptime] fuse_fwht: bool,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let k_grp = p / 4usize;
    let wn = p % 4usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;

    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 32usize;
    let vec4_k = h_u / 4usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let sc_stride = scales_per_row_u32 as usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 132usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 132usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 256usize);

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let exp_row_base = exp_id * dff_u;

    let c_g = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c_u = cmma::Matrix::<f32>::from_value(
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

    let xt_in = tid / 32usize;
    let xk_v = tid % 32usize;
    let tx_v0 = xt_in < cnt;
    let x_row0 = if tx_v0 {
        (tile_meta[tm + 2usize + xt_in * 2usize] as usize) * vec4_k
    } else {
        0usize
    };
    let tx_v1 = (xt_in + 8usize) < cnt;
    let x_row1 = if tx_v1 {
        (tile_meta[tm + 2usize + (xt_in + 8usize) * 2usize] as usize) * vec4_k
    } else {
        0usize
    };
    let sh_x0 = xt_in * 132usize + xk_v * 4usize;
    let sh_x1 = (xt_in + 8usize) * 132usize + xk_v * 4usize;

    let wr_in = tid / 4usize;
    let w_kh = tid % 4usize;
    let g_row = r_base + wr_in;
    let row_valid = g_row < dff_u;
    let exp_row = exp_row_base + g_row;
    let w_off = wr_in * 132usize + w_kh * 32usize;
    let k_base_sub = k_grp * 64usize;
    let w_n_base = (wn * 16usize) * 132usize;

    if !tx_v0 {
        let z = f16::new(0.0f32);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x0 + c] = z;
        }
    }
    if !tx_v1 {
        let z = f16::new(0.0f32);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x1 + c] = z;
        }
    }

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_v_base = (blk_base / 2usize) * 16usize + xk_v;
        if tx_v0 {
            let xv = x[x_row0 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x0 + c] = f16::cast_from(xv.extract(c));
            }
        }
        if tx_v1 {
            let xv = x[x_row1 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x1 + c] = f16::cast_from(xv.extract(c));
            }
        }

        let blk_idx = blk_base + w_kh;
        if comptime!(act_kind != 4u32) {
            dequant_q8_0_soa_row32_f16(
                gate_qs,
                gate_sc,
                &mut sh_w,
                row_valid,
                exp_row,
                vec4s_stride,
                sc_stride,
                blk_idx,
                w_off,
            );
            sync_cube();
            #[unroll]
            for k_sub in 0..4usize {
                let k_off = k_base_sub + k_sub * 16usize;
                cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 132usize), 132u32);
                cmma::load(
                    &mut b_mat,
                    sh_w.slice(w_n_base + k_off, 64usize * 132usize),
                    132u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_g, &c_g);
            }
            sync_cube();
        }

        dequant_q8_0_soa_row32_f16(
            up_qs,
            up_sc,
            &mut sh_w,
            row_valid,
            exp_row,
            vec4s_stride,
            sc_stride,
            blk_idx,
            w_off,
        );
        sync_cube();
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_base_sub + k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 132usize), 132u32);
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, 64usize * 132usize),
                132u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_u, &c_u);
        }
        sync_cube();

        blk_base += 4usize;
    }

    let p_lo = p * 256usize;
    let p_hi = (p + 4usize) * 256usize;
    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut g2 = 0.0f32;
    let mut g3 = 0.0f32;
    let mut g4 = 0.0f32;
    let mut g5 = 0.0f32;
    let mut g6 = 0.0f32;
    let mut g7 = 0.0f32;
    if comptime!(act_kind != 4u32) {
        cmma::store(
            sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
            &c_g,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_cube();
        if k_grp == 0usize {
            g0 = sh_out[p_lo + lane] + sh_out[p_hi + lane];
            g1 = sh_out[p_lo + lane + 32usize] + sh_out[p_hi + lane + 32usize];
            g2 = sh_out[p_lo + lane + 64usize] + sh_out[p_hi + lane + 64usize];
            g3 = sh_out[p_lo + lane + 96usize] + sh_out[p_hi + lane + 96usize];
            g4 = sh_out[p_lo + lane + 128usize] + sh_out[p_hi + lane + 128usize];
            g5 = sh_out[p_lo + lane + 160usize] + sh_out[p_hi + lane + 160usize];
            g6 = sh_out[p_lo + lane + 192usize] + sh_out[p_hi + lane + 192usize];
            g7 = sh_out[p_lo + lane + 224usize] + sh_out[p_hi + lane + 224usize];
        }
        sync_cube();
    }

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_u,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();

    if fuse_fwht {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut s4 = 0.0f32;
        let mut s5 = 0.0f32;
        let mut s6 = 0.0f32;
        let mut s7 = 0.0f32;
        if k_grp == 0usize {
            s0 = moe_act_val(
                g0,
                sh_out[p_lo + lane] + sh_out[p_hi + lane],
                alpha,
                limit,
                act_kind,
            );
            s1 = moe_act_val(
                g1,
                sh_out[p_lo + lane + 32usize] + sh_out[p_hi + lane + 32usize],
                alpha,
                limit,
                act_kind,
            );
            s2 = moe_act_val(
                g2,
                sh_out[p_lo + lane + 64usize] + sh_out[p_hi + lane + 64usize],
                alpha,
                limit,
                act_kind,
            );
            s3 = moe_act_val(
                g3,
                sh_out[p_lo + lane + 96usize] + sh_out[p_hi + lane + 96usize],
                alpha,
                limit,
                act_kind,
            );
            s4 = moe_act_val(
                g4,
                sh_out[p_lo + lane + 128usize] + sh_out[p_hi + lane + 128usize],
                alpha,
                limit,
                act_kind,
            );
            s5 = moe_act_val(
                g5,
                sh_out[p_lo + lane + 160usize] + sh_out[p_hi + lane + 160usize],
                alpha,
                limit,
                act_kind,
            );
            s6 = moe_act_val(
                g6,
                sh_out[p_lo + lane + 192usize] + sh_out[p_hi + lane + 192usize],
                alpha,
                limit,
                act_kind,
            );
            s7 = moe_act_val(
                g7,
                sh_out[p_lo + lane + 224usize] + sh_out[p_hi + lane + 224usize],
                alpha,
                limit,
                act_kind,
            );
        }
        sync_cube();
        if k_grp == 0usize {
            let wn16 = wn * 16usize;
            let idx0 = lane;
            sh_out[(idx0 / 16usize) * 64usize + wn16 + (idx0 % 16usize)] = s0;
            let idx1 = lane + 32usize;
            sh_out[(idx1 / 16usize) * 64usize + wn16 + (idx1 % 16usize)] = s1;
            let idx2 = lane + 64usize;
            sh_out[(idx2 / 16usize) * 64usize + wn16 + (idx2 % 16usize)] = s2;
            let idx3 = lane + 96usize;
            sh_out[(idx3 / 16usize) * 64usize + wn16 + (idx3 % 16usize)] = s3;
            let idx4 = lane + 128usize;
            sh_out[(idx4 / 16usize) * 64usize + wn16 + (idx4 % 16usize)] = s4;
            let idx5 = lane + 160usize;
            sh_out[(idx5 / 16usize) * 64usize + wn16 + (idx5 % 16usize)] = s5;
            let idx6 = lane + 192usize;
            sh_out[(idx6 / 16usize) * 64usize + wn16 + (idx6 % 16usize)] = s6;
            let idx7 = lane + 224usize;
            sh_out[(idx7 / 16usize) * 64usize + wn16 + (idx7 % 16usize)] = s7;
        }
        sync_cube();
        let blk32 = p % 2usize;
        let m_grp = p / 2usize;
        let out_col = r_base + blk32 * 32usize + lane;
        let col_ok = out_col < dff_u;
        let lane_u32 = lane as u32;
        #[unroll]
        for pass in 0..4usize {
            let lm = pass * 4usize + m_grp;
            if lm < cnt {
                let v = sh_out[lm * 64usize + blk32 * 32usize + lane];
                let rv = moe_shuffle_fwht32_lane(v, lane_u32);
                if col_ok {
                    let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
                        + (tile_meta[tm + 3usize + lm * 2usize] as usize);
                    act_out[sl * dff_u + out_col] = rv;
                }
            }
        }
    } else if k_grp == 0usize {
        let out_row_base = r_base + wn * 16usize;
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            0usize,
            g0,
            alpha,
            limit,
            act_kind,
        );
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            1usize,
            g1,
            alpha,
            limit,
            act_kind,
        );
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            2usize,
            g2,
            alpha,
            limit,
            act_kind,
        );
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            3usize,
            g3,
            alpha,
            limit,
            act_kind,
        );
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            4usize,
            g4,
            alpha,
            limit,
            act_kind,
        );
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            5usize,
            g5,
            alpha,
            limit,
            act_kind,
        );
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            6usize,
            g6,
            alpha,
            limit,
            act_kind,
        );
        write_uprog24_swiglu_splitk_elem(
            tile_meta,
            &sh_out,
            act_out,
            tm,
            p_lo,
            p_hi,
            out_row_base,
            cnt,
            dff_u,
            ku,
            lane,
            7usize,
            g7,
            alpha,
            limit,
            act_kind,
        );
    }
}

/// 16-wave/CU (`29,312 B` LDS -> 2 WGs/CU) `M16 x N64 x K128` Split-K2 hardware WMMA Stage 2
/// for `Q8_0SoA` MoE.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_down_q8_0_soa_wmma_tile16_k128_w256_kernel(
    down_qs: &[Vector<u32, Const<4>>],
    down_sc: &[u32],
    act: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    tile_count: &[u32],
    slot_out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let k_grp = p / 4usize;
    let wn = p % 4usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;

    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 32usize;
    let vec4_k = dff_u / 4usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let sc_stride = scales_per_row_u32 as usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 132usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 132usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 256usize);

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let exp_row_base = exp_id * h_u;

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

    let xt_in = tid / 32usize;
    let xk_v = tid % 32usize;
    let tx_v0 = xt_in < cnt;
    let sl_0 = if tx_v0 {
        ((tile_meta[tm + 2usize + xt_in * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + xt_in * 2usize] as usize))
            * vec4_k
    } else {
        0usize
    };
    let tx_v1 = (xt_in + 8usize) < cnt;
    let sl_1 = if tx_v1 {
        ((tile_meta[tm + 2usize + (xt_in + 8usize) * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + (xt_in + 8usize) * 2usize] as usize))
            * vec4_k
    } else {
        0usize
    };
    let sh_x0 = xt_in * 132usize + xk_v * 4usize;
    let sh_x1 = (xt_in + 8usize) * 132usize + xk_v * 4usize;

    let wr_in = tid / 4usize;
    let w_kh = tid % 4usize;
    let g_row = r_base + wr_in;
    let row_valid = g_row < h_u;
    let exp_row = exp_row_base + g_row;
    let w_off = wr_in * 132usize + w_kh * 32usize;
    let k_base_sub = k_grp * 64usize;
    let w_n_base = (wn * 16usize) * 132usize;

    if !tx_v0 {
        let z = f16::new(0.0f32);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x0 + c] = z;
        }
    }
    if !tx_v1 {
        let z = f16::new(0.0f32);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x1 + c] = z;
        }
    }

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_v_base = (blk_base / 2usize) * 16usize + xk_v;
        if tx_v0 {
            let xv = act[sl_0 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x0 + c] = f16::cast_from(xv.extract(c));
            }
        }
        if tx_v1 {
            let xv = act[sl_1 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x1 + c] = f16::cast_from(xv.extract(c));
            }
        }

        let blk_idx = blk_base + w_kh;
        dequant_q8_0_soa_row32_f16(
            down_qs,
            down_sc,
            &mut sh_w,
            row_valid,
            exp_row,
            vec4s_stride,
            sc_stride,
            blk_idx,
            w_off,
        );
        sync_cube();

        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_base_sub + k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 132usize), 132u32);
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, 64usize * 132usize),
                132u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
        }
        sync_cube();

        blk_base += 4usize;
    }

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();

    if k_grp == 0usize {
        let p_lo = p * 256usize;
        let p_hi = (p + 4usize) * 256usize;
        let out_row_base = r_base + wn * 16usize;
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let lm = idx / 16usize;
            let gr = out_row_base + (idx % 16usize);
            if lm < cnt && gr < h_u {
                let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
                    + (tile_meta[tm + 3usize + lm * 2usize] as usize);
                slot_out[sl * h_u + gr] = sh_out[p_lo + idx] + sh_out[p_hi + idx];
            }
        }
    }
}

/// Grouped tile-16 hardware WMMA Stage 1 for `Q8_0SoA` MoE prefill.
/// Returns `false` if alignment/batch/device preconditions are not met.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_q8_0_soa_grouped_wmma(
    dev: &UmaDevice,
    gate_qs: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_sc: &GpuBuffer,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    tiles_prebuilt: bool,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
    fuse_fwht: bool,
) -> bool {
    if batch == 0 || k_used == 0 {
        return true;
    }
    if !moe_rq_wmma_tile16_eligible(dev, batch, h, d_ff, k_used)
        || !x.len.is_multiple_of(4)
        || !gate_qs.len.is_multiple_of(4)
        || !up_qs.len.is_multiple_of(4)
        || !qs_row_stride_u32.is_multiple_of(4)
    {
        return false;
    }
    let n_slots = batch * k_used;
    let n_experts = (gate_sc.len / (d_ff * scales_per_row_u32).max(1)).clamp(1, MAX_EXPERTS_GPU);
    let max_tiles = (n_slots / 16 + n_experts).min(n_slots).max(1);
    let needed_meta = max_tiles * 34;
    let owned_tm;
    let owned_tc;
    let (tm_buf, tc_buf, build_now) = match tile_scratch {
        Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc, !tiles_prebuilt),
        _ => {
            owned_tm = dev.empty_u32(needed_meta);
            owned_tc = dev.empty_u32(1);
            (&owned_tm, &owned_tc, true)
        }
    };
    if build_now {
        moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);
    }
    unsafe {
        moe_stage1_q8_0_soa_wmma_tile16_k128_w256_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(64) as u32, max_tiles as u32, 1),
            CubeDim::new_1d(256),
            gate_qs.as_vec4_arg(),
            gate_sc.as_arg(),
            up_qs.as_vec4_arg(),
            up_sc.as_arg(),
            x.as_vec4_arg(),
            tm_buf.as_arg(),
            tc_buf.as_arg(),
            act_out.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            alpha,
            limit,
            act_kind,
            fuse_fwht,
        );
    }
    dev.record_launch();
    true
}

/// Grouped tile-16 hardware WMMA Stage 2 for `Q8_0SoA` MoE prefill.
/// Returns `false` if alignment/batch/device preconditions are not met.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_q8_0_soa_grouped_wmma(
    dev: &UmaDevice,
    down_qs: &GpuBuffer,
    down_sc: &GpuBuffer,
    act: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    tiles_prebuilt: bool,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) -> bool {
    if batch == 0 || k_used == 0 {
        return true;
    }
    if !moe_rq_wmma_tile16_eligible(dev, batch, d_ff, h, k_used)
        || !act.len.is_multiple_of(4)
        || !down_qs.len.is_multiple_of(4)
        || !qs_row_stride_u32.is_multiple_of(4)
    {
        return false;
    }
    let n_slots = batch * k_used;
    let n_experts = (down_sc.len / (h * scales_per_row_u32).max(1)).clamp(1, MAX_EXPERTS_GPU);
    let max_tiles = (n_slots / 16 + n_experts).min(n_slots).max(1);
    let needed_meta = max_tiles * 34;
    let owned_tm;
    let owned_tc;
    let (tm_buf, tc_buf, build_now) = match tile_scratch {
        Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc, !tiles_prebuilt),
        _ => {
            owned_tm = dev.empty_u32(needed_meta);
            owned_tc = dev.empty_u32(1);
            (&owned_tm, &owned_tc, true)
        }
    };
    if build_now {
        moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);
    }
    let needed_slots = n_slots * h;
    let owned_slot_out;
    let slot_out = match slot_scratch {
        Some(s) if s.len >= needed_slots => s,
        _ => {
            owned_slot_out = dev.empty_f32(needed_slots);
            &owned_slot_out
        }
    };
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    unsafe {
        moe_down_q8_0_soa_wmma_tile16_k128_w256_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(64) as u32, max_tiles as u32, 1),
            CubeDim::new_1d(256),
            down_qs.as_vec4_arg(),
            down_sc.as_arg(),
            act.as_vec4_arg(),
            tm_buf.as_arg(),
            tc_buf.as_arg(),
            slot_out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
        );
    }
    dev.record_launch();
    launch_moe_reduce_slots_with_shared(
        dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
    );
    true
}

/// Grouped tile-16 hardware WMMA forward for `Q8_0SoA` MoE prefill.
/// Returns `false` if alignment/batch/device preconditions are not met.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_q8_0_soa_grouped_wmma(
    dev: &UmaDevice,
    gate_qs: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_qs: &GpuBuffer,
    down_sc: &GpuBuffer,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_scratch: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_qs_row_stride_u32: usize,
    gu_scales_per_row_u32: usize,
    dn_qs_row_stride_u32: usize,
    dn_scales_per_row_u32: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
) -> bool {
    if !moe_rq_wmma_tile16_eligible(dev, batch, h, d_ff, k_used)
        || !moe_rq_wmma_tile16_eligible(dev, batch, d_ff, h, k_used)
        || !x.len.is_multiple_of(4)
        || !act_scratch.len.is_multiple_of(4)
        || !gate_qs.len.is_multiple_of(4)
        || !up_qs.len.is_multiple_of(4)
        || !down_qs.len.is_multiple_of(4)
        || !gu_qs_row_stride_u32.is_multiple_of(4)
        || !dn_qs_row_stride_u32.is_multiple_of(4)
    {
        return false;
    }
    let n_slots = batch * k_used;
    let n_experts = (gate_sc.len / (d_ff * gu_scales_per_row_u32).max(1)).clamp(1, MAX_EXPERTS_GPU);
    let max_tiles = (n_slots / 16 + n_experts).min(n_slots).max(1);
    let needed_meta = max_tiles * 34;
    let owned_tm;
    let owned_tc;
    let (tm_buf, tc_buf) = match tile_scratch {
        Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc),
        _ => {
            owned_tm = dev.empty_u32(needed_meta);
            owned_tc = dev.empty_u32(1);
            (&owned_tm, &owned_tc)
        }
    };
    moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);
    let ok1 = moe_stage1_q8_0_soa_grouped_wmma(
        dev,
        gate_qs,
        gate_sc,
        up_qs,
        up_sc,
        x,
        top_idx,
        Some((tm_buf, tc_buf)),
        true,
        act_scratch,
        batch,
        h,
        d_ff,
        k_used,
        gu_qs_row_stride_u32,
        gu_scales_per_row_u32,
        alpha,
        limit,
        act_kind,
        false,
    );
    if !ok1 {
        return false;
    }
    moe_stage2_q8_0_soa_grouped_wmma(
        dev,
        down_qs,
        down_sc,
        act_scratch,
        top_idx,
        top_w,
        shared_out,
        slot_scratch,
        Some((tm_buf, tc_buf)),
        true,
        out,
        batch,
        h,
        d_ff,
        k_used,
        dn_qs_row_stride_u32,
        dn_scales_per_row_u32,
    )
}
