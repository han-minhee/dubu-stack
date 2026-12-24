use super::super::q8_0_q8_1_base::*;
use super::super::*;
use super::q8_0_word_dot_f32;
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use half::f16;

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn batched_head_gemv_q8_0_f32_b1_kernel(
    qs: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows_per_head: u32,
    cols_per_head: u32,
    out_head_stride: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let r0 = ((CUBE_POS_X * n_planes + PLANE_POS) * 2u32) as usize;
    let r1 = r0 + 1usize;
    let h = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rph = rows_per_head as usize;
    let words_per_row = (cols_per_head as usize) / 4usize;
    let qs_stride = qs_row_stride_u32 as usize;
    let spr_u = scales_per_row_u32 as usize;
    let out_stride = out_head_stride as usize;

    let v0 = r0 < rph;
    let v1 = r1 < rph;
    let w_row0 = h * rph + r0;
    let w_row1 = h * rph + r1;
    let x_base = h * words_per_row;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    if v0 {
        let mut w = lane;
        while w < words_per_row {
            let b = w / 8usize;
            let s_off = b / 2usize;
            let hi = (b % 2usize) != 0usize;
            let xv = x[x_base + w];

            let sw0 = scales[w_row0 * spr_u + s_off];
            let d0 = select(hi, unpack_f16_hi(sw0), unpack_f16_lo(sw0));
            let qw0 = qs[w_row0 * qs_stride + w];
            acc0 = fma(d0, q8_0_word_dot_f32(qw0, xv), acc0);

            if v1 {
                let sw1 = scales[w_row1 * spr_u + s_off];
                let d1 = select(hi, unpack_f16_hi(sw1), unpack_f16_lo(sw1));
                let qw1 = qs[w_row1 * qs_stride + w];
                acc1 = fma(d1, q8_0_word_dot_f32(qw1, xv), acc1);
            }
            w += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    if UNIT_POS_PLANE == 0u32 && v0 {
        out[h * out_stride + r0] = s0;
        if v1 {
            out[h * out_stride + r1] = s1;
        }
    }
}
/// Batched per-head `Q8_0 x Q8_1` `dp4a` GEMV/GEMM (`[batch, n_heads, cols] * [n_heads, rows, cols]^T`),
/// tiling 4 or 8 tokens per plane so prefill reuses weight loads and writing with configurable `out_head_stride`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn batched_head_gemv_q8_0_q8_1_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    batch: u32,
    n_heads: u32,
    rows_per_head: u32,
    cols_per_head: u32,
    out_head_stride: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] tile8: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let r = (CUBE_POS_X * n_planes + PLANE_POS) as usize;
    let h = CUBE_POS_Y as usize;
    let tile_w = select(tile8, 8usize, 4usize);
    let t_base = (CUBE_POS_Z as usize) * tile_w;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let b_u = batch as usize;
    let nh = n_heads as usize;
    let rph = rows_per_head as usize;
    let blocks_per_row = (cols_per_head as usize) / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_u = scales_per_row_u32 as usize;
    let out_stride = out_head_stride as usize;

    let valid_r = r < rph;
    let w_row = h * rph + r;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut acc4 = 0.0f32;
    let mut acc5 = 0.0f32;
    let mut acc6 = 0.0f32;
    let mut acc7 = 0.0f32;

    if valid_r {
        let mut b = lane;
        while b < blocks_per_row {
            let qb = b * 2usize;
            let p0 = w_row * vec4s_stride + qb;
            let q_lo = qs[p0];
            let q_hi = qs[p0 + 1usize];
            let sw = scales[w_row * spr_u + b / 2usize];
            let d0 = select((b % 2usize) != 0usize, unpack_f16_hi(sw), unpack_f16_lo(sw));

            let tb0 = (t_base * nh + h) * blocks_per_row + b;
            let xq0_lo = x_qs[tb0 * 2usize];
            let xq0_hi = x_qs[tb0 * 2usize + 1usize];
            acc0 = fma(
                d0 * x_scales[tb0],
                f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                    q_hi,
                    xq0_hi,
                    q8_0_q8_1_vec4_dot_acc(q_lo, xq0_lo, 0i32),
                )),
                acc0,
            );
            if t_base + 1usize < b_u {
                let tb1 = ((t_base + 1usize) * nh + h) * blocks_per_row + b;
                let xq1_lo = x_qs[tb1 * 2usize];
                let xq1_hi = x_qs[tb1 * 2usize + 1usize];
                acc1 = fma(
                    d0 * x_scales[tb1],
                    f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                        q_hi,
                        xq1_hi,
                        q8_0_q8_1_vec4_dot_acc(q_lo, xq1_lo, 0i32),
                    )),
                    acc1,
                );
            }
            if t_base + 2usize < b_u {
                let tb2 = ((t_base + 2usize) * nh + h) * blocks_per_row + b;
                let xq2_lo = x_qs[tb2 * 2usize];
                let xq2_hi = x_qs[tb2 * 2usize + 1usize];
                acc2 = fma(
                    d0 * x_scales[tb2],
                    f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                        q_hi,
                        xq2_hi,
                        q8_0_q8_1_vec4_dot_acc(q_lo, xq2_lo, 0i32),
                    )),
                    acc2,
                );
            }
            if t_base + 3usize < b_u {
                let tb3 = ((t_base + 3usize) * nh + h) * blocks_per_row + b;
                let xq3_lo = x_qs[tb3 * 2usize];
                let xq3_hi = x_qs[tb3 * 2usize + 1usize];
                acc3 = fma(
                    d0 * x_scales[tb3],
                    f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                        q_hi,
                        xq3_hi,
                        q8_0_q8_1_vec4_dot_acc(q_lo, xq3_lo, 0i32),
                    )),
                    acc3,
                );
            }
            if tile8 {
                if t_base + 4usize < b_u {
                    let tb4 = ((t_base + 4usize) * nh + h) * blocks_per_row + b;
                    let xq4_lo = x_qs[tb4 * 2usize];
                    let xq4_hi = x_qs[tb4 * 2usize + 1usize];
                    acc4 = fma(
                        d0 * x_scales[tb4],
                        f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                            q_hi,
                            xq4_hi,
                            q8_0_q8_1_vec4_dot_acc(q_lo, xq4_lo, 0i32),
                        )),
                        acc4,
                    );
                }
                if t_base + 5usize < b_u {
                    let tb5 = ((t_base + 5usize) * nh + h) * blocks_per_row + b;
                    let xq5_lo = x_qs[tb5 * 2usize];
                    let xq5_hi = x_qs[tb5 * 2usize + 1usize];
                    acc5 = fma(
                        d0 * x_scales[tb5],
                        f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                            q_hi,
                            xq5_hi,
                            q8_0_q8_1_vec4_dot_acc(q_lo, xq5_lo, 0i32),
                        )),
                        acc5,
                    );
                }
                if t_base + 6usize < b_u {
                    let tb6 = ((t_base + 6usize) * nh + h) * blocks_per_row + b;
                    let xq6_lo = x_qs[tb6 * 2usize];
                    let xq6_hi = x_qs[tb6 * 2usize + 1usize];
                    acc6 = fma(
                        d0 * x_scales[tb6],
                        f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                            q_hi,
                            xq6_hi,
                            q8_0_q8_1_vec4_dot_acc(q_lo, xq6_lo, 0i32),
                        )),
                        acc6,
                    );
                }
                if t_base + 7usize < b_u {
                    let tb7 = ((t_base + 7usize) * nh + h) * blocks_per_row + b;
                    let xq7_lo = x_qs[tb7 * 2usize];
                    let xq7_hi = x_qs[tb7 * 2usize + 1usize];
                    acc7 = fma(
                        d0 * x_scales[tb7],
                        f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                            q_hi,
                            xq7_hi,
                            q8_0_q8_1_vec4_dot_acc(q_lo, xq7_lo, 0i32),
                        )),
                        acc7,
                    );
                }
            }
            b += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    let s4 = if tile8 {
        plane_sum(acc4)
    } else {
        f32::new(0.0)
    };
    let s5 = if tile8 {
        plane_sum(acc5)
    } else {
        f32::new(0.0)
    };
    let s6 = if tile8 {
        plane_sum(acc6)
    } else {
        f32::new(0.0)
    };
    let s7 = if tile8 {
        plane_sum(acc7)
    } else {
        f32::new(0.0)
    };
    if UNIT_POS_PLANE == 0u32 && valid_r {
        out[(t_base * nh + h) * out_stride + r] = s0;
        if t_base + 1usize < b_u {
            out[((t_base + 1usize) * nh + h) * out_stride + r] = s1;
        }
        if t_base + 2usize < b_u {
            out[((t_base + 2usize) * nh + h) * out_stride + r] = s2;
        }
        if t_base + 3usize < b_u {
            out[((t_base + 3usize) * nh + h) * out_stride + r] = s3;
        }
        if tile8 {
            if t_base + 4usize < b_u {
                out[((t_base + 4usize) * nh + h) * out_stride + r] = s4;
            }
            if t_base + 5usize < b_u {
                out[((t_base + 5usize) * nh + h) * out_stride + r] = s5;
            }
            if t_base + 6usize < b_u {
                out[((t_base + 6usize) * nh + h) * out_stride + r] = s6;
            }
            if t_base + 7usize < b_u {
                out[((t_base + 7usize) * nh + h) * out_stride + r] = s7;
            }
        }
    }
}
/// Launch batched per-head `Q8_0` projection (`[batch, n_heads, cols] -> [batch, n_heads, out_head_stride]`).
#[allow(clippy::too_many_arguments)]
pub fn batched_head_gemv_q8_0(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_heads: usize,
    rows_per_head: usize,
    cols_per_head: usize,
    out_head_stride: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    if batch == 0 || n_heads == 0 || rows_per_head == 0 {
        return;
    }
    let pdim = dev.profile.plane_dim.max(32);
    let cube_dim = (pdim * 4).clamp(128, 256);
    let n_planes = cube_dim / pdim;
    if batch == 1 && cols_per_head.is_multiple_of(32) {
        let cubes_x = (rows_per_head as u32).div_ceil(n_planes * 2).max(1);
        unsafe {
            batched_head_gemv_q8_0_f32_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, n_heads as u32, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_arg(),
                scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows_per_head as u32,
                cols_per_head as u32,
                out_head_stride as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
            );
        }
        dev.record_launch();
        return;
    }
    quantize_f32_to_q8_1(dev, x, x_q8_qs, x_q8_scales, batch * n_heads, cols_per_head);
    let cubes_x = (rows_per_head as u32).div_ceil(n_planes).max(1);
    let tile8 = batch > 4;
    let tile_w = if tile8 { 8 } else { 4 };
    let cubes_z = batch.div_ceil(tile_w).max(1) as u32;
    unsafe {
        batched_head_gemv_q8_0_q8_1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, n_heads as u32, cubes_z),
            CubeDim::new_1d(cube_dim),
            qs.as_vec4_arg(),
            scales.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            out.as_arg(),
            batch as u32,
            n_heads as u32,
            rows_per_head as u32,
            cols_per_head as u32,
            out_head_stride as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            tile8,
        );
    }
    dev.record_launch();
}
/// Fused `Q8_1(gate)` + dual `Q8_0SoA` `gain`/`forget` `dp4a` GEMV + `loop_gate_blend` (`batch == 1`, `cols <= 1024`, Wave32).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q8_0_loop_blend_b1_kernel(
    gain_qs: &[Vector<u32, Const<4>>],
    gain_scales: &[f16],
    forget_qs: &[Vector<u32, Const<4>>],
    forget_scales: &[f16],
    gate_f32: &[f32],
    cur: &[f32],
    msg: &[f32],
    out: &mut [f32],
    cur_off: u32,
    msg_off: u32,
    out_off: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
) {
    let p_pos = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let row = (CUBE_POS_X as usize) * 4usize + p_pos;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let blocks_per_row = cols_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut sh_x_qs = Shared::<[u32]>::new_slice(256usize);
    let mut sh_x_sc = Shared::<[f32]>::new_slice(32usize);
    let mut sh_q_i8 = Shared::<[i32]>::new_slice(128usize);

    let mut blk = p_pos;
    while blk < blocks_per_row {
        let v = gate_f32[blk * 32usize + lane];
        let amax = plane_max(f32::abs(v));
        let d = amax / 127.0f32;
        let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
        sh_q_i8[p_pos * 32usize + lane] =
            i32::cast_from(f32::clamp(f32::round(v * inv_d), -127.0f32, 127.0f32));
        sync_plane();
        if lane == 0usize {
            sh_x_sc[blk] = d;
        }
        if lane < 8usize {
            let base = p_pos * 32usize + lane * 4usize;
            let q0 = sh_q_i8[base];
            let q1 = sh_q_i8[base + 1usize];
            let q2 = sh_q_i8[base + 2usize];
            let q3 = sh_q_i8[base + 3usize];
            sh_x_qs[blk * 8usize + lane] = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
        }
        sync_plane();
        blk += 4usize;
    }
    sync_cube();

    let mut g_acc = 0.0f32;
    let mut f_acc = 0.0f32;
    if row < rows_u {
        let mut b = lane;
        while b < blocks_per_row {
            let qb = b * 8usize;
            let mut xq0 = Vector::<u32, Const<4>>::empty();
            xq0.insert(0usize, sh_x_qs[qb]);
            xq0.insert(1usize, sh_x_qs[qb + 1usize]);
            xq0.insert(2usize, sh_x_qs[qb + 2usize]);
            xq0.insert(3usize, sh_x_qs[qb + 3usize]);
            let mut xq1 = Vector::<u32, Const<4>>::empty();
            xq1.insert(0usize, sh_x_qs[qb + 4usize]);
            xq1.insert(1usize, sh_x_qs[qb + 5usize]);
            xq1.insert(2usize, sh_x_qs[qb + 6usize]);
            xq1.insert(3usize, sh_x_qs[qb + 7usize]);

            let q_idx = row * vec4s_stride + b * 2usize;
            let dg = q8_0_q8_1_vec4_dot_acc(
                gain_qs[q_idx + 1usize],
                xq1,
                q8_0_q8_1_vec4_dot(gain_qs[q_idx], xq0),
            );
            let df = q8_0_q8_1_vec4_dot_acc(
                forget_qs[q_idx + 1usize],
                xq1,
                q8_0_q8_1_vec4_dot(forget_qs[q_idx], xq0),
            );
            let xs = sh_x_sc[b];
            let s_idx = row * spr_f16 + b;
            let gs = f32::cast_from(gain_scales[s_idx]) * xs;
            let fs = f32::cast_from(forget_scales[s_idx]) * xs;
            g_acc += f32::cast_from(dg) * gs;
            f_acc += f32::cast_from(df) * fs;
            b += 32usize;
        }
    }
    let g_sum = plane_sum(g_acc);
    let f_sum = plane_sum(f_acc);
    if lane == 0usize && row < rows_u {
        let f_w = crate::kernels::activation::tanh_safe(f_sum);
        let g_w = crate::kernels::activation::tanh_safe(g_sum);
        out[(out_off as usize) + row] =
            (1.0f32 - f_w) * cur[(cur_off as usize) + row] + g_w * msg[(msg_off as usize) + row];
    }
}
/// Fused `Q8_1(gate)` + dual `Q8_0SoA` `gain`/`forget` `dp4a` GEMV + `loop_gate_blend` (`batch == 1`, `cols <= 1024`).
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_loop_blend_b1(
    dev: &Device,
    gain_qs: &GpuBuffer,
    gain_scales: &GpuBuffer,
    forget_qs: &GpuBuffer,
    forget_scales: &GpuBuffer,
    gate_f32: &GpuBuffer,
    cur: &GpuBuffer,
    cur_off: usize,
    msg: &GpuBuffer,
    msg_off: usize,
    out: &GpuBuffer,
    out_off: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    assert!(
        cols <= 1024 && cols.is_multiple_of(32),
        "gemv_q8_0_loop_blend_b1 requires cols <= 1024 and cols % 32 == 0"
    );
    let cubes_x = rows.div_ceil(4).max(1) as u32;
    unsafe {
        gemv_q8_0_loop_blend_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, 1, 1),
            CubeDim::new_1d(128),
            gain_qs.as_arg(),
            gain_scales.as_arg(),
            forget_qs.as_arg(),
            forget_scales.as_arg(),
            gate_f32.as_arg(),
            cur.as_arg(),
            msg.as_arg(),
            out.as_arg(),
            cur_off as u32,
            msg_off as u32,
            out_off as u32,
            rows as u32,
            cols as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
        );
    }
    dev.record_launch();
}
