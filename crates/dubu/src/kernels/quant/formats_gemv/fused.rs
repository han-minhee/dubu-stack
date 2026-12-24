use super::super::*;
use super::dot_uprog46_row_block_q8_1;
use crate::kernels::backend::{Device, GpuBuffer};

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog46_q8_1_hc_up_collapse_fwht_blocksum_b1_kernel(
    plane_b4: &[Vector<u32, Const<2>>],
    plane_b2: &[Vector<u32, Const<2>>],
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
    #[comptime] prefix_bits: u32,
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
        for s in 0..hc_u {
            let row = s * h_u + d;
            let mut gate_part = 0.0f32;
            let mut k_blk = b_idx;
            while k_blk < bpr {
                gate_part += dot_uprog46_row_block_q8_1(
                    plane_b4,
                    plane_b2,
                    scales,
                    x_qs,
                    x_scales,
                    x_sums,
                    row,
                    bpr,
                    k_blk,
                    prefix_bits,
                );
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
/// Fused Qwen4 HC up + sigmoid collapse (+ optional FWHT + `Q8_1_BlockSum`) for `UProg45`/`UProg46`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog46_q8_1_hc_up_collapse_fwht_blocksum_b1(
    dev: &Device,
    plane_b4: &GpuBuffer,
    plane_b2: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    xn: &GpuBuffer,
    out_f32: Option<&GpuBuffer>,
    out_q8_1: Option<(&GpuBuffer, &GpuBuffer)>,
    out_fwht_q8: Option<(&GpuBuffer, &GpuBuffer, Option<&GpuBuffer>)>,
    hc: usize,
    h: usize,
    hc_lr: usize,
    prefix_bits: u8,
) {
    assert!(
        hc_lr.is_multiple_of(32) && h.is_multiple_of(32) && dev.plane_size_min >= 32,
        "gemv_uprog46_q8_1_hc_up_collapse_fwht_blocksum_b1 requires hc_lr%32==0, h%32==0, plane_size_min>=32"
    );
    let (write_f32, f32_buf) = match out_f32 {
        Some(b) => (true, b),
        None => (false, xn),
    };
    let (write_q8_1, q8_qs, q8_sc) = match out_q8_1 {
        Some((qs, sc)) => (true, qs, sc),
        None => (false, x_qs, x_scales),
    };
    let (write_fwht_q8, write_fwht_sums, f_qs, f_sc, f_sums) = match out_fwht_q8 {
        Some((qs, sc, Some(su))) => (true, true, qs, sc, su),
        Some((qs, sc, None)) => (true, false, qs, sc, x_sums),
        None => (false, false, x_qs, x_scales, x_sums),
    };
    unsafe {
        gemv_uprog46_q8_1_hc_up_collapse_fwht_blocksum_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(32) as u32, 1, 1),
            CubeDim::new_1d(256),
            plane_b4.as_vec2_arg(),
            plane_b2.as_vec2_arg(),
            scales.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            x_sums.as_arg(),
            xn.as_arg(),
            f32_buf.as_arg(),
            q8_qs.as_arg(),
            q8_sc.as_arg(),
            f_qs.as_arg(),
            f_sc.as_arg(),
            f_sums.as_arg(),
            hc as u32,
            h as u32,
            hc_lr as u32,
            (prefix_bits as u32).clamp(4, 6),
            write_f32,
            write_q8_1,
            write_fwht_q8,
            write_fwht_sums,
        );
    }
    dev.record_launch();
}
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog24_gate_up_swiglu_fwht_q8_1_blocksum_b1_kernel(
    g_hi: &[Vector<u32, Const<2>>],
    g_lo: &[Vector<u32, Const<2>>],
    g_sc: &[u32],
    u_hi: &[Vector<u32, Const<2>>],
    u_lo: &[Vector<u32, Const<2>>],
    u_sc: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    out_q8_sums: &mut [u32],
    rows: u32,
    cols: u32,
) {
    let blk32 = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let lane = UNIT_POS_PLANE as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;
    let d_sub = tid / 8usize;
    let b_idx = tid % 8usize;
    let row = blk32 * 32usize + d_sub;

    let mut sh_act = Shared::<[f32]>::new_slice(32usize);

    if row < rows_u {
        let rq = row / 4usize;
        let s_sh = ((row & 3usize) * 8usize) as u32;
        let mut g_acc = 0.0f32;
        let mut u_acc = 0.0f32;
        let mut k_blk = b_idx;
        while k_blk < bpr {
            let xv0 = x_qs[k_blk * 2usize];
            let xv1 = x_qs[k_blk * 2usize + 1usize];
            let xd = x_scales[k_blk];
            let x_bias = 7.5f32 * f32::cast_from(x_sums[k_blk]);

            let ghv = g_hi[row * bpr + k_blk];
            let glv = g_lo[row * bpr + k_blk];
            let uhv = u_hi[row * bpr + k_blk];
            let ulv = u_lo[row * bpr + k_blk];
            let mut g_hi_dot = 0i32;
            let mut g_lo_dot = 0i32;
            let mut u_hi_dot = 0i32;
            let mut u_lo_dot = 0i32;
            let gh0 = ghv.extract(0usize);
            let gl0 = glv.extract(0usize);
            let uh0 = uhv.extract(0usize);
            let ul0 = ulv.extract(0usize);
            #[unroll]
            for k4 in 0..4usize {
                let xw = i32::reinterpret(xv0.extract(k4));
                let sh = (k4 * 8usize) as u32;
                g_hi_dot = dp4a(i32::reinterpret(spread_2bit_x4(gh0 >> sh)), xw, g_hi_dot);
                g_lo_dot = dp4a(i32::reinterpret(spread_2bit_x4(gl0 >> sh)), xw, g_lo_dot);
                u_hi_dot = dp4a(i32::reinterpret(spread_2bit_x4(uh0 >> sh)), xw, u_hi_dot);
                u_lo_dot = dp4a(i32::reinterpret(spread_2bit_x4(ul0 >> sh)), xw, u_lo_dot);
            }
            let gh1 = ghv.extract(1usize);
            let gl1 = glv.extract(1usize);
            let uh1 = uhv.extract(1usize);
            let ul1 = ulv.extract(1usize);
            #[unroll]
            for k4 in 0..4usize {
                let xw = i32::reinterpret(xv1.extract(k4));
                let sh = (k4 * 8usize) as u32;
                g_hi_dot = dp4a(i32::reinterpret(spread_2bit_x4(gh1 >> sh)), xw, g_hi_dot);
                g_lo_dot = dp4a(i32::reinterpret(spread_2bit_x4(gl1 >> sh)), xw, g_lo_dot);
                u_hi_dot = dp4a(i32::reinterpret(spread_2bit_x4(uh1 >> sh)), xw, u_hi_dot);
                u_lo_dot = dp4a(i32::reinterpret(spread_2bit_x4(ul1 >> sh)), xw, u_lo_dot);
            }
            let gs = unpack_ue5m3(g_sc[rq * bpr + k_blk] >> s_sh);
            let us = unpack_ue5m3(u_sc[rq * bpr + k_blk] >> s_sh);
            g_acc = fma(
                gs * xd,
                f32::cast_from((g_hi_dot << 2i32) + g_lo_dot) - x_bias,
                g_acc,
            );
            u_acc = fma(
                us * xd,
                f32::cast_from((u_hi_dot << 2i32) + u_lo_dot) - x_bias,
                u_acc,
            );
            k_blk += 8usize;
        }
        g_acc += plane_shuffle_xor(g_acc, 4u32);
        g_acc += plane_shuffle_xor(g_acc, 2u32);
        g_acc += plane_shuffle_xor(g_acc, 1u32);
        u_acc += plane_shuffle_xor(u_acc, 4u32);
        u_acc += plane_shuffle_xor(u_acc, 2u32);
        u_acc += plane_shuffle_xor(u_acc, 1u32);
        if b_idx == 0usize {
            let silu_g = g_acc / (1.0f32 + f32::exp(-g_acc));
            sh_act[d_sub] = silu_g * u_acc;
        }
    }
    sync_cube();

    if PLANE_POS == 0u32 {
        let val = sh_act[lane];
        let rot = crate::kernels::norm::shuffle_fwht32_lane(val, lane as u32);
        crate::kernels::hyperconn::quantize_subblock32_q8_1_inner(
            rot,
            true,
            lane,
            blk32,
            0usize,
            rows_u / 32usize,
            out_q8_qs,
            out_q8_scales,
            out_q8_sums,
            true,
        );
    }
}
/// Fused `batch == 1` Wave32 `UProg24` `gate + up + SwiGLU + block-32 FWHT + Q8_1_BlockSum`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog24_gate_up_swiglu_fwht_q8_1_blocksum_b1(
    dev: &Device,
    g_hi: &GpuBuffer,
    g_lo: &GpuBuffer,
    g_sc: &GpuBuffer,
    u_hi: &GpuBuffer,
    u_lo: &GpuBuffer,
    u_sc: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out_q8_qs: &GpuBuffer,
    out_q8_scales: &GpuBuffer,
    out_q8_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    assert!(
        rows.is_multiple_of(32) && cols.is_multiple_of(32) && dev.has_fixed_plane_dim(32),
        "gemv_uprog24_gate_up_swiglu_fwht_q8_1_blocksum_b1 requires rows%32==0, cols%32==0, Wave32"
    );
    unsafe {
        gemv_uprog24_gate_up_swiglu_fwht_q8_1_blocksum_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static((rows / 32) as u32, 1, 1),
            CubeDim::new_1d(256),
            g_hi.as_vec2_arg(),
            g_lo.as_vec2_arg(),
            g_sc.as_arg(),
            u_hi.as_vec2_arg(),
            u_lo.as_vec2_arg(),
            u_sc.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            x_sums.as_arg(),
            out_q8_qs.as_arg(),
            out_q8_scales.as_arg(),
            out_q8_sums.as_arg(),
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1_kernel(
    g_b4: &[Vector<u32, Const<2>>],
    g_b2: &[Vector<u32, Const<2>>],
    g_sc: &[u32],
    u_b4: &[Vector<u32, Const<2>>],
    u_b2: &[Vector<u32, Const<2>>],
    u_sc: &[u32],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    x_sums: &[i32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    out_q8_sums: &mut [u32],
    rows: u32,
    cols: u32,
    #[comptime] prefix_bits: u32,
) {
    let blk32 = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let lane = UNIT_POS_PLANE as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;
    let d_sub = tid / 8usize;
    let b_idx = tid % 8usize;
    let row = blk32 * 32usize + d_sub;

    let mut sh_act = Shared::<[f32]>::new_slice(32usize);

    if row < rows_u {
        let mut g_acc = 0.0f32;
        let mut u_acc = 0.0f32;
        let mut k_blk = b_idx;
        while k_blk < bpr {
            g_acc += dot_uprog46_row_block_q8_1(
                g_b4,
                g_b2,
                g_sc,
                x_qs,
                x_scales,
                x_sums,
                row,
                bpr,
                k_blk,
                prefix_bits,
            );
            u_acc += dot_uprog46_row_block_q8_1(
                u_b4,
                u_b2,
                u_sc,
                x_qs,
                x_scales,
                x_sums,
                row,
                bpr,
                k_blk,
                prefix_bits,
            );
            k_blk += 8usize;
        }
        g_acc += plane_shuffle_xor(g_acc, 4u32);
        g_acc += plane_shuffle_xor(g_acc, 2u32);
        g_acc += plane_shuffle_xor(g_acc, 1u32);
        u_acc += plane_shuffle_xor(u_acc, 4u32);
        u_acc += plane_shuffle_xor(u_acc, 2u32);
        u_acc += plane_shuffle_xor(u_acc, 1u32);
        if b_idx == 0usize {
            let silu_g = g_acc / (1.0f32 + f32::exp(-g_acc));
            sh_act[d_sub] = silu_g * u_acc;
        }
    }
    sync_cube();

    if PLANE_POS == 0u32 {
        let val = sh_act[lane];
        let rot = crate::kernels::norm::shuffle_fwht32_lane(val, lane as u32);
        crate::kernels::hyperconn::quantize_subblock32_q8_1_inner(
            rot,
            true,
            lane,
            blk32,
            0usize,
            rows_u / 32usize,
            out_q8_qs,
            out_q8_scales,
            out_q8_sums,
            true,
        );
    }
}
/// Fused `batch == 1` Wave32 `UProg45`/`UProg46` `gate + up + SwiGLU + block-32 FWHT + Q8_1_BlockSum`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1(
    dev: &Device,
    g_b4: &GpuBuffer,
    g_b2: &GpuBuffer,
    g_sc: &GpuBuffer,
    u_b4: &GpuBuffer,
    u_b2: &GpuBuffer,
    u_sc: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out_q8_qs: &GpuBuffer,
    out_q8_scales: &GpuBuffer,
    out_q8_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_bits: u8,
) {
    assert!(
        rows.is_multiple_of(32) && cols.is_multiple_of(32) && dev.has_fixed_plane_dim(32),
        "gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1 requires rows%32==0, cols%32==0, Wave32"
    );
    unsafe {
        gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static((rows / 32) as u32, 1, 1),
            CubeDim::new_1d(256),
            g_b4.as_vec2_arg(),
            g_b2.as_vec2_arg(),
            g_sc.as_arg(),
            u_b4.as_vec2_arg(),
            u_b2.as_vec2_arg(),
            u_sc.as_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            x_sums.as_arg(),
            out_q8_qs.as_arg(),
            out_q8_scales.as_arg(),
            out_q8_sums.as_arg(),
            rows as u32,
            cols as u32,
            (prefix_bits as u32).clamp(4, 6),
        );
    }
    dev.record_launch();
}
