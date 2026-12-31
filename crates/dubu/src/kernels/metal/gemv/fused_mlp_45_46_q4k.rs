use super::*;

/// Apple Silicon single-launch fused `U_PROG45` (`DQ5`) `gate + up + SwiGLU/GeGLU` decode GEMV
/// (`rpp=2` = 2 output rows / 4 weight rows per Wave32 simdgroup with 64-bit `uint2` Row-Quad
/// loads and 128-bit `float4` `x_rot` shared across all 4 weight rows).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog45_gate_up_act_metal_kernel(
    g_b4: &[Vector<u32, Const<2>>],
    g_b1: &[Vector<u32, Const<2>>],
    g_scales: &[u32],
    u_b4: &[Vector<u32, Const<2>>],
    u_b1: &[Vector<u32, Const<2>>],
    u_scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] act_kind: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rp = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rp * 2usize;
    let row1 = row0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;

    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut u0 = 0.0f32;
    let mut u1 = 0.0f32;

    if row0 < rows_u {
        let rq = rp / 2usize;
        let pair = rp & 1usize;
        let sc_sh = (pair * 16usize) as u32;

        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;
            let gsw = g_scales[base] >> sc_sh;
            let usw = u_scales[base] >> sc_sh;
            let gs0 = unpack_ue5m3(gsw);
            let gs1 = unpack_ue5m3(gsw >> 8u32);
            let us0 = unpack_ue5m3(usw);
            let us1 = unpack_ue5m3(usw >> 8u32);

            let gm = g_b1[base * 2usize + pair];
            let um = u_b1[base * 2usize + pair];
            let gm0 = gm.extract(0usize);
            let gm1 = gm.extract(1usize);
            let um0 = um.extract(0usize);
            let um1 = um.extract(1usize);

            let mut gd0 = 0.0f32;
            let mut gd1 = 0.0f32;
            let mut ud0 = 0.0f32;
            let mut ud1 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for chunk in 0..4usize {
                let gw = g_b4[(base * 4usize + chunk) * 2usize + pair];
                let uw = u_b4[(base * 4usize + chunk) * 2usize + pair];
                let gw0 = gw.extract(0usize);
                let gw1 = gw.extract(1usize);
                let uw0 = uw.extract(0usize);
                let uw1 = uw.extract(1usize);
                let xb = b_idx * 8usize + chunk * 2usize;

                #[unroll]
                for half_c in 0..2usize {
                    let xv = x_rot[xb + half_c];
                    sum_x += hsum_vec4(xv);
                    let sh4 = (half_c * 16usize) as u32;
                    let sh1 = (chunk * 8usize + half_c * 4usize) as u32;
                    gd0 = dot4_u5_scalar(gw0 >> sh4, gm0 >> sh1, xv, gd0);
                    gd1 = dot4_u5_scalar(gw1 >> sh4, gm1 >> sh1, xv, gd1);
                    ud0 = dot4_u5_scalar(uw0 >> sh4, um0 >> sh1, xv, ud0);
                    ud1 = dot4_u5_scalar(uw1 >> sh4, um1 >> sh1, xv, ud1);
                }
            }

            let bias = 15.5f32 * sum_x;
            g0 = fma(gs0, gd0 - bias, g0);
            g1 = fma(gs1, gd1 - bias, g1);
            u0 = fma(us0, ud0 - bias, u0);
            u1 = fma(us1, ud1 - bias, u1);
            b_idx += stride;
        }
    }

    let fg0 = plane_sum(g0);
    let fu0 = plane_sum(u0);
    let fg1 = plane_sum(g1);
    let fu1 = plane_sum(u1);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = metal_mlp_act(fg0, fu0, act_kind);
        if row1 < rows_u {
            out[row1] = metal_mlp_act(fg1, fu1, act_kind);
        }
    }
}

/// Launch single-launch fused Metal `U_PROG45` (`DQ5`) `gate + up + SwiGLU/GeGLU` decode GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog45_gate_up_act_metal(
    dev: &Device,
    g_b4: &GpuBuffer,
    g_b1: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_b4: &GpuBuffer,
    u_b1: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    act: MetalMlpAct,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || !cols.is_multiple_of(32)
        || !g_b4.len.is_multiple_of(2)
        || !g_b1.len.is_multiple_of(2)
        || !u_b4.len.is_multiple_of(2)
        || !u_b1.len.is_multiple_of(2)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let (enabled, _, cdim_override) = metal_dq_gemv_cfg();
    if !enabled {
        return false;
    }
    let cdim = metal_gemv_cdim_for_tier(
        rows,
        dev.profile.estimated_bandwidth_gbs,
        dev.profile.last_level_cache_bytes,
        cdim_override,
    );
    let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(2), cdim);
    unsafe {
        gemv_uprog45_gate_up_act_metal_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            g_b4.as_vec2_arg(),
            g_b1.as_vec2_arg(),
            g_scales.as_arg(),
            u_b4.as_vec2_arg(),
            u_b1.as_vec2_arg(),
            u_scales.as_arg(),
            x_rot.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            act as u32,
        );
    }
    dev.record_launch();
    true
}

/// Apple Silicon single-launch fused `U_PROG46` (`DQ6`) `gate + up + SwiGLU/GeGLU` decode GEMV
/// (`rpp=2` = 2 output rows / 4 weight rows per Wave32 simdgroup with 64-bit `uint2` Row-Quad
/// loads and 128-bit `float4` `x_rot` shared across all 4 weight rows).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog46_gate_up_act_metal_kernel(
    g_b4: &[Vector<u32, Const<2>>],
    g_b2: &[Vector<u32, Const<2>>],
    g_scales: &[u32],
    u_b4: &[Vector<u32, Const<2>>],
    u_b2: &[Vector<u32, Const<2>>],
    u_scales: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] act_kind: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rp = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rp * 2usize;
    let row1 = row0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let bpr = (cols as usize) / 32usize;

    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut u0 = 0.0f32;
    let mut u1 = 0.0f32;

    if row0 < rows_u {
        let rq = rp / 2usize;
        let pair = rp & 1usize;
        let sc_sh = (pair * 16usize) as u32;

        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;
            let gsw = g_scales[base] >> sc_sh;
            let usw = u_scales[base] >> sc_sh;
            let gs0 = unpack_ue5m3(gsw);
            let gs1 = unpack_ue5m3(gsw >> 8u32);
            let us0 = unpack_ue5m3(usw);
            let us1 = unpack_ue5m3(usw >> 8u32);

            let mut gd0 = 0.0f32;
            let mut gd1 = 0.0f32;
            let mut ud0 = 0.0f32;
            let mut ud1 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let gl = g_b2[(base * 2usize + half) * 2usize + pair];
                let ul = u_b2[(base * 2usize + half) * 2usize + pair];
                let gl0 = gl.extract(0usize);
                let gl1 = gl.extract(1usize);
                let ul0 = ul.extract(0usize);
                let ul1 = ul.extract(1usize);

                #[unroll]
                for c_sub in 0..2usize {
                    let chunk = half * 2usize + c_sub;
                    let gw = g_b4[(base * 4usize + chunk) * 2usize + pair];
                    let uw = u_b4[(base * 4usize + chunk) * 2usize + pair];
                    let gw0 = gw.extract(0usize);
                    let gw1 = gw.extract(1usize);
                    let uw0 = uw.extract(0usize);
                    let uw1 = uw.extract(1usize);
                    let xb = b_idx * 8usize + chunk * 2usize;

                    #[unroll]
                    for half_c in 0..2usize {
                        let xv = x_rot[xb + half_c];
                        sum_x += hsum_vec4(xv);
                        let sh4 = (half_c * 16usize) as u32;
                        let sh2 = ((c_sub * 2usize + half_c) * 8usize) as u32;
                        gd0 = dot4_u6_scalar(gw0 >> sh4, gl0 >> sh2, xv, gd0);
                        gd1 = dot4_u6_scalar(gw1 >> sh4, gl1 >> sh2, xv, gd1);
                        ud0 = dot4_u6_scalar(uw0 >> sh4, ul0 >> sh2, xv, ud0);
                        ud1 = dot4_u6_scalar(uw1 >> sh4, ul1 >> sh2, xv, ud1);
                    }
                }
            }

            let bias = 31.5f32 * sum_x;
            g0 = fma(gs0, gd0 - bias, g0);
            g1 = fma(gs1, gd1 - bias, g1);
            u0 = fma(us0, ud0 - bias, u0);
            u1 = fma(us1, ud1 - bias, u1);
            b_idx += stride;
        }
    }

    let fg0 = plane_sum(g0);
    let fu0 = plane_sum(u0);
    let fg1 = plane_sum(g1);
    let fu1 = plane_sum(u1);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = metal_mlp_act(fg0, fu0, act_kind);
        if row1 < rows_u {
            out[row1] = metal_mlp_act(fg1, fu1, act_kind);
        }
    }
}

/// Launch single-launch fused Metal `U_PROG46` (`DQ6`) `gate + up + SwiGLU/GeGLU` decode GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog46_gate_up_act_metal(
    dev: &Device,
    g_b4: &GpuBuffer,
    g_b2: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_b4: &GpuBuffer,
    u_b2: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    act: MetalMlpAct,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || !cols.is_multiple_of(32)
        || !g_b4.len.is_multiple_of(2)
        || !g_b2.len.is_multiple_of(2)
        || !u_b4.len.is_multiple_of(2)
        || !u_b2.len.is_multiple_of(2)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let (enabled, _, cdim_override) = metal_dq_gemv_cfg();
    if !enabled {
        return false;
    }
    let cdim = metal_gemv_cdim_for_tier(
        rows,
        dev.profile.estimated_bandwidth_gbs,
        dev.profile.last_level_cache_bytes,
        cdim_override,
    );
    let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(2), cdim);
    unsafe {
        gemv_uprog46_gate_up_act_metal_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            g_b4.as_vec2_arg(),
            g_b2.as_vec2_arg(),
            g_scales.as_arg(),
            u_b4.as_vec2_arg(),
            u_b2.as_vec2_arg(),
            u_scales.as_arg(),
            x_rot.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            act as u32,
        );
    }
    dev.record_launch();
    true
}

/// Apple Silicon single-launch fused `Q4_K` SoA `gate + up + SwiGLU/GeGLU` decode GEMV (`B=1`).
///
/// Supports both compact 148 B (`Q4KSoACompact`, `compact == true`) and legacy 160 B (`Q4KSoA`,
/// `compact == false`) layouts. One Wave32 simdgroup computes `gate[row]` + `up[row]` (2 weight
/// rows/simdgroup, sharing 128-bit `float4` activation loads and eliminating 2 launches + both
/// intermediate DRAM buffers).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_q4k_soa_gate_up_act_metal_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_sm: &[u32],
    u_qs: &[Vector<u32, Const<4>>],
    u_sm: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] compact: bool,
    #[comptime] act_kind: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let blocks_per_row = (cols as usize) / 256usize;
    let v_end = blocks_per_row * 8usize;
    let sm_stride = if compact { 5usize } else { 8usize };
    let sm_row = blocks_per_row * sm_stride;

    let mut g_acc = 0.0f32;
    let mut u_acc = 0.0f32;

    if row < rows_u {
        let rq = row * v_end;
        let rsm = row * sm_row;

        let mut v_idx = lane;
        while v_idx < v_end {
            let b_idx = v_idx >> 3usize;
            let local_v = v_idx & 7usize;
            let chunk = local_v >> 1usize;
            let half = local_v & 1usize;
            let xv_base = b_idx * 64usize + chunk * 16usize + half * 4usize;

            let (gd1, gm1, gd2, gm2) = if compact {
                unpack_q4k_compact_chunk(g_sm, rsm + b_idx * 5usize, chunk)
            } else {
                let sm0 = g_sm[rsm + b_idx * 8usize + chunk * 2usize];
                let sm1 = g_sm[rsm + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            };
            let (ud1, um1, ud2, um2) = if compact {
                unpack_q4k_compact_chunk(u_sm, rsm + b_idx * 5usize, chunk)
            } else {
                let sm0 = u_sm[rsm + b_idx * 8usize + chunk * 2usize];
                let sm1 = u_sm[rsm + b_idx * 8usize + chunk * 2usize + 1usize];
                (
                    unpack_f16_lo(sm0),
                    unpack_f16_hi(sm0),
                    unpack_f16_lo(sm1),
                    unpack_f16_hi(sm1),
                )
            };

            let qv_g = g_qs[rq + v_idx];
            let qv_u = u_qs[rq + v_idx];

            let mut x_lo_sum = 0.0f32;
            let mut x_hi_sum = 0.0f32;
            let mut gd_lo = 0.0f32;
            let mut gd_hi = 0.0f32;
            let mut ud_lo = 0.0f32;
            let mut ud_hi = 0.0f32;

            #[unroll]
            for wi in 0..4usize {
                let xlo = x[xv_base + wi];
                let xhi = x[xv_base + 8usize + wi];
                let qg = qv_g.extract(wi);
                let qu = qv_u.extract(wi);

                #[unroll]
                for bi in 0..4usize {
                    let sh = (bi * 8usize) as u32;
                    let xl = xlo.extract(bi);
                    let xh = xhi.extract(bi);
                    x_lo_sum += xl;
                    x_hi_sum += xh;

                    let bg = (qg >> sh) & 0xFFu32;
                    gd_lo = fma(u4_to_f32_magic(bg & 0x0Fu32), xl, gd_lo);
                    gd_hi = fma(u4_to_f32_magic(bg >> 4u32), xh, gd_hi);

                    let bu = (qu >> sh) & 0xFFu32;
                    ud_lo = fma(u4_to_f32_magic(bu & 0x0Fu32), xl, ud_lo);
                    ud_hi = fma(u4_to_f32_magic(bu >> 4u32), xh, ud_hi);
                }
            }

            g_acc += (gd1 * gd_lo - gm1 * x_lo_sum) + (gd2 * gd_hi - gm2 * x_hi_sum);
            u_acc += (ud1 * ud_lo - um1 * x_lo_sum) + (ud2 * ud_hi - um2 * x_hi_sum);
            v_idx += stride;
        }
    }

    let g = plane_sum(g_acc);
    let u = plane_sum(u_acc);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        out[row] = metal_mlp_act(g, u, act_kind);
    }
}

/// Launch single-launch fused Metal `Q4_K` SoA (`compact` 148 B or legacy 160 B) `gate + up + act`
/// decode GEMV (`B=1`).
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_q4k_gate_up_act_metal(
    dev: &Device,
    g_qs: &GpuBuffer,
    g_sm: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_sm: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    compact: bool,
    act: MetalMlpAct,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || rows < 32
        || cols < 256
        || !cols.is_multiple_of(256)
        || !g_qs.len.is_multiple_of(4)
        || !u_qs.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let (enabled, _, cdim_override) = metal_dq_gemv_cfg();
    if !enabled {
        return false;
    }
    let cdim = metal_gemv_cdim_for_tier(
        rows,
        dev.profile.estimated_bandwidth_gbs,
        dev.profile.last_level_cache_bytes,
        cdim_override,
    );
    let (cube_dim, cubes_x, cubes_y) = metal_gemv_grid_rpp(dev, rows, cdim, 1);
    unsafe {
        gemv_q4k_soa_gate_up_act_metal_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            g_qs.as_vec4_arg(),
            g_sm.as_arg(),
            u_qs.as_vec4_arg(),
            u_sm.as_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            compact,
            act as u32,
        );
    }
    dev.record_launch();
    true
}
