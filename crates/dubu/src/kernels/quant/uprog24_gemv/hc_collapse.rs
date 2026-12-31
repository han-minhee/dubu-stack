use super::super::*;
use super::dp4a::{
    gemv_uprog24_draft_q8_1_dp4a_pair_w16_kernel, gemv_uprog24_verify_q8_1_dp4a_w16_kernel,
};
use crate::kernels::backend::{Device, GpuBuffer};

/// Fused `U_PROG24` HC-up `[hc * h, hc_lr]` + gated stream collapse + plain `Q8_1`
/// (+ optional `FWHT_32` + `Q8_1_BlockSum` + optional F32 output) for `batch == 1`.
/// Eliminates the `q4_hc_gate` `[hc * h]` DRAM roundtrip, standalone `qwen4_hc_collapse_gated_q8_1`,
/// and standalone `fwht_rows_block32_q8_1_blocksum`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::quant) fn gemv_uprog24_q8_1_hc_up_collapse_fwht_blocksum_b1_kernel(
    plane_hi: &[Vector<u32, Const<2>>],
    plane_lo: &[Vector<u32, Const<2>>],
    scales: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    xn: &[f32],
    out_f32: &mut [f32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    out_fwht_qs: &mut [u32],
    out_fwht_scales: &mut [f32],
    out_fwht_sums: &mut [u32],
    hc: u32,
    h: u32,
    hc_lr: u32,
    #[comptime] write_f32: bool,
    #[comptime] write_q8_1: bool,
    #[comptime] write_fwht_q8: bool,
    #[comptime] write_fwht_sums: bool,
) {
    let blk32 = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let lane = UNIT_POS_PLANE as usize;
    let h_u = h as usize;
    let hc_u = hc as usize;
    let bpr = (hc_lr as usize) / 32usize;
    let inv_hc = 1.0f32 / f32::cast_from(hc);

    let d_sub = tid / 8usize;
    let b_idx = tid % 8usize;
    let d = blk32 * 32usize + d_sub;

    let mut sh_cur = Shared::<[f32]>::new_slice(32usize);

    if d < h_u {
        let mut cur_acc = 0.0f32;
        if bpr == 8usize {
            // Fast path for hc_lr == 256: hoist X Q8_1 loads across all `hc` streams.
            let xv0 = x_qs[b_idx * 2usize];
            let xv1 = x_qs[b_idx * 2usize + 1usize];
            let xd = x_scales[b_idx];
            let x_bias = 7.5f32 * f32::cast_from(x_sums[b_idx]);
            for s in 0..hc_u {
                let row = s * h_u + d;
                let rq = row / 4usize;
                let s_sh = ((row % 4usize) * 8usize) as u32;
                let hv = plane_hi[row * 8usize + b_idx];
                let lv = plane_lo[row * 8usize + b_idx];
                let mut dot_hi = 0i32;
                let mut dot_lo = 0i32;
                let h0 = hv.extract(0usize);
                let l0 = lv.extract(0usize);
                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv0.extract(k4));
                    let sh = (k4 * 8usize) as u32;
                    dot_hi = dp4a(i32::reinterpret(spread_2bit_x4(h0 >> sh)), xw, dot_hi);
                    dot_lo = dp4a(i32::reinterpret(spread_2bit_x4(l0 >> sh)), xw, dot_lo);
                }
                let h1 = hv.extract(1usize);
                let l1 = lv.extract(1usize);
                #[unroll]
                for k4 in 0..4usize {
                    let xw = i32::reinterpret(xv1.extract(k4));
                    let sh = (k4 * 8usize) as u32;
                    dot_hi = dp4a(i32::reinterpret(spread_2bit_x4(h1 >> sh)), xw, dot_hi);
                    dot_lo = dp4a(i32::reinterpret(spread_2bit_x4(l1 >> sh)), xw, dot_lo);
                }
                let dot = (dot_hi << 2i32) + dot_lo;
                let ws = unpack_ue5m3(scales[rq * 8usize + b_idx] >> s_sh);
                let mut gate_s = ws * xd * (f32::cast_from(dot) - x_bias);
                gate_s += plane_shuffle_xor(gate_s, 4u32);
                gate_s += plane_shuffle_xor(gate_s, 2u32);
                gate_s += plane_shuffle_xor(gate_s, 1u32);
                if b_idx == 0usize {
                    let sig = 1.0f32 / (1.0f32 + f32::exp(-gate_s));
                    cur_acc = fma(xn[row], sig, cur_acc);
                }
            }
        } else {
            for s in 0..hc_u {
                let row = s * h_u + d;
                let rq = row / 4usize;
                let s_sh = ((row % 4usize) * 8usize) as u32;
                let mut gate_part = 0.0f32;
                let mut k_blk = b_idx;
                while k_blk < bpr {
                    let hv = plane_hi[row * bpr + k_blk];
                    let lv = plane_lo[row * bpr + k_blk];
                    let mut dot_hi = 0i32;
                    let mut dot_lo = 0i32;
                    #[unroll]
                    for half in 0..2usize {
                        let h_w = hv.extract(half);
                        let l_w = lv.extract(half);
                        let xv = x_qs[k_blk * 2usize + half];
                        #[unroll]
                        for k4 in 0..4usize {
                            let xw = i32::reinterpret(xv.extract(k4));
                            let sh = (k4 * 8usize) as u32;
                            dot_hi = dp4a(i32::reinterpret(spread_2bit_x4(h_w >> sh)), xw, dot_hi);
                            dot_lo = dp4a(i32::reinterpret(spread_2bit_x4(l_w >> sh)), xw, dot_lo);
                        }
                    }
                    let dot = (dot_hi << 2i32) + dot_lo;
                    let ws = unpack_ue5m3(scales[rq * bpr + k_blk] >> s_sh);
                    let xd = x_scales[k_blk];
                    let x_bias = 7.5f32 * f32::cast_from(x_sums[k_blk]);
                    gate_part = fma(ws * xd, f32::cast_from(dot) - x_bias, gate_part);
                    k_blk += 8usize;
                }
                gate_part += plane_shuffle_xor(gate_part, 4u32);
                gate_part += plane_shuffle_xor(gate_part, 2u32);
                gate_part += plane_shuffle_xor(gate_part, 1u32);
                if b_idx == 0usize {
                    let sig = 1.0f32 / (1.0f32 + f32::exp(-gate_part));
                    cur_acc = fma(xn[row], sig, cur_acc);
                }
            }
        }
        if b_idx == 0usize {
            sh_cur[d_sub] = cur_acc * inv_hc;
        }
    }
    sync_cube();

    if PLANE_POS == 0u32 {
        let active = lane < 32usize;
        let idx = select(active, lane, 0usize);
        let d_out = blk32 * 32usize + idx;
        let in_bounds = active && d_out < h_u;
        let val = select(in_bounds, sh_cur[idx], 0.0f32);
        if comptime!(write_f32) && in_bounds {
            out_f32[d_out] = val;
        }
        let h_bpr = h_u / 32usize;
        if comptime!(write_q8_1) {
            crate::kernels::hyperconn::quantize_subblock32_q8_1_inner(
                val,
                in_bounds,
                idx,
                blk32,
                0usize,
                h_bpr,
                out_q8_qs,
                out_q8_scales,
                out_fwht_sums,
                false,
            );
        }
        if comptime!(write_fwht_q8) {
            let rot = crate::kernels::norm::shuffle_fwht32_lane(val, idx as u32);
            crate::kernels::hyperconn::quantize_subblock32_q8_1_inner(
                rot,
                in_bounds,
                idx,
                blk32,
                0usize,
                h_bpr,
                out_fwht_qs,
                out_fwht_scales,
                out_fwht_sums,
                write_fwht_sums,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_q8_1_hc_up_collapse_fwht_blocksum_b1(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    xn: &GpuBuffer,
    out_opt: Option<&GpuBuffer>,
    q8_1_out: Option<(&GpuBuffer, &GpuBuffer)>,
    fwht_q8_out: Option<(&GpuBuffer, &GpuBuffer, Option<&GpuBuffer>)>,
    hc: usize,
    h: usize,
    hc_lr: usize,
) {
    assert!(
        hc_lr.is_multiple_of(32)
            && h.is_multiple_of(32)
            && plane_hi.len.is_multiple_of(2)
            && plane_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && dev.plane_size_min >= 32,
        "gemv_uprog24_q8_1_hc_up_collapse_fwht_blocksum_b1 requires hc_lr%32==0, h%32==0, plane_size_min>=32"
    );
    let write_f32 = out_opt.is_some();
    let write_q8_1 = q8_1_out.is_some();
    let write_fwht_q8 = fwht_q8_out.is_some();
    let write_fwht_sums = fwht_q8_out.is_some_and(|(_, _, s)| s.is_some());
    assert!(write_f32 || write_q8_1 || write_fwht_q8);
    let f32_buf = out_opt.unwrap_or(xn);
    let (q8_qs, q8_sc) = q8_1_out.unwrap_or((xn, xn));
    let (f_qs, f_sc, f_sm) = fwht_q8_out.unwrap_or((xn, xn, None));
    let f_sm_buf = f_sm.unwrap_or(xn);
    let blocks = (h / 32).max(1) as u32;
    unsafe {
        gemv_uprog24_q8_1_hc_up_collapse_fwht_blocksum_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new_1d(256),
            plane_hi.as_vec2_arg(),
            plane_lo.as_vec2_arg(),
            scales.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            x_q8_sums.as_arg(),
            xn.as_arg(),
            f32_buf.as_arg(),
            q8_qs.as_arg(),
            q8_sc.as_arg(),
            f_qs.as_arg(),
            f_sc.as_arg(),
            f_sm_buf.as_arg(),
            hc as u32,
            h as u32,
            hc_lr as u32,
            write_f32,
            write_q8_1,
            write_fwht_q8,
            write_fwht_sums,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_draft_q8_1_dp4a(
    dev: &Device,
    plane_hi: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    assert!(
        cols.is_multiple_of(32)
            && plane_hi.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && dev.plane_size_min >= 16,
        "gemv_uprog24_draft_q8_1_dp4a requires cols%32==0, vec2 plane_hi, vec4 q8_1, plane_size_min>=16"
    );
    let cube_dim = 64u32;
    let total_cubes = (rows as u32).div_ceil(8).max(1);
    let cubes_y = total_cubes.div_ceil(65535).max(1);
    let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
    unsafe {
        gemv_uprog24_draft_q8_1_dp4a_pair_w16_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_hi.as_vec2_arg(),
            scales.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_verify_q8_1_dp4a(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    if batch <= 1 {
        gemv_uprog24_full_q8_1_dp4a(
            dev,
            plane_hi,
            plane_lo,
            scales,
            x_q8_qs,
            x_q8_scales,
            out,
            rows,
            cols,
        );
        return;
    }
    assert!(
        (2..=15).contains(&batch)
            && cols.is_multiple_of(32)
            && plane_hi.len.is_multiple_of(2)
            && plane_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
            && dev.plane_size_min >= 16,
        "gemv_uprog24_verify_q8_1_dp4a requires batch in 2..=15, cols%32==0, vec2 weights, vec4 q8_1, plane_size_min>=16"
    );
    let cube_dim = 64u32;
    let total_cubes = (rows as u32).div_ceil(8).max(1);
    let cubes_y = total_cubes.div_ceil(65535).max(1);
    let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
    unsafe {
        gemv_uprog24_verify_q8_1_dp4a_w16_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            plane_hi.as_vec2_arg(),
            plane_lo.as_vec2_arg(),
            scales.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            batch as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}
