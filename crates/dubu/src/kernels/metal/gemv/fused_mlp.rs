use super::*;

/// Fused gated-MLP activation kind for Apple Silicon single-launch `gate + up + act` GEMV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalMlpAct {
    /// `silu(gate) * up = (gate / (1 + exp(-gate))) * up` (Qwen / Llama / MuseGlimmer / MiniMax).
    SwiGlu = 0,
    /// `gelu_tanh(gate) * up = 0.5 * gate * (1 + tanh(sqrt(2/pi) * (gate + 0.044715 * gate^3))) * up` (Gemma 4).
    GeGlu = 1,
}

#[cube]
#[inline]
pub(super) fn metal_tanh_safe(x: f32) -> f32 {
    let ax = f32::abs(x);
    let e = f32::exp(-2.0f32 * ax);
    let t = (1.0f32 - e) / (1.0f32 + e);
    select(x >= 0.0f32, t, -t)
}

#[cube]
#[inline]
pub(super) fn metal_mlp_act(g: f32, u: f32, #[comptime] act_kind: u32) -> f32 {
    if comptime!(act_kind == 1u32) {
        let inner = 0.797_884_6f32 * g * fma(0.044715f32, g * g, 1.0f32);
        0.5f32 * g * (1.0f32 + metal_tanh_safe(inner)) * u
    } else {
        (g / (1.0f32 + f32::exp(-g))) * u
    }
}

#[cube]
#[inline]
pub(super) fn uprog24_dot4_scalar(hh: u32, ll: u32, xv: Vector<f32, Const<4>>, acc: f32) -> f32 {
    fma(
        u4_to_f32_magic(((hh >> 4u32) & 12u32) | ((ll >> 6u32) & 3u32)),
        xv.extract(3usize),
        fma(
            u4_to_f32_magic(((hh >> 2u32) & 12u32) | ((ll >> 4u32) & 3u32)),
            xv.extract(2usize),
            fma(
                u4_to_f32_magic((hh & 12u32) | ((ll >> 2u32) & 3u32)),
                xv.extract(1usize),
                fma(
                    u4_to_f32_magic(((hh << 2u32) & 12u32) | (ll & 3u32)),
                    xv.extract(0usize),
                    acc,
                ),
            ),
        ),
    )
}

/// Apple Silicon single-launch fused `U_PROG24` (`DQ4`) `gate + up + SwiGLU/GeGLU` decode GEMV.
///
/// One Wave32 simdgroup computes `gate[row]` and `up[row]` simultaneously (2 weight rows/simdgroup,
/// matching `rpp=2` register pressure while reading `x_rot` ONCE via 128-bit `float4` and
/// eliminating both intermediate `gate`/`up` DRAM buffers and 2 kernel launches).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uprog24_gate_up_act_metal_kernel(
    g_hi: &[Vector<u32, Const<4>>],
    g_lo: &[Vector<u32, Const<4>>],
    g_scales: &[Vector<u32, Const<2>>],
    u_hi: &[Vector<u32, Const<4>>],
    u_lo: &[Vector<u32, Const<4>>],
    u_scales: &[Vector<u32, Const<2>>],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] act_kind: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let pairs_per_row = (cols as usize) / 64usize;

    let mut g_acc = 0.0f32;
    let mut u_acc = 0.0f32;

    if row < rows_u {
        let rq = row / 4usize;
        let sc_sh = ((row & 3usize) * 8usize) as u32;
        let r_off = row * pairs_per_row;
        let sc_row = rq * pairs_per_row;

        let mut p_idx = lane;
        while p_idx < pairs_per_row {
            let gsp = g_scales[sc_row + p_idx];
            let usp = u_scales[sc_row + p_idx];
            let ghv = g_hi[r_off + p_idx];
            let glv = g_lo[r_off + p_idx];
            let uhv = u_hi[r_off + p_idx];
            let ulv = u_lo[r_off + p_idx];

            #[unroll]
            for blk_in_pair in 0..2usize {
                let gs = unpack_ue5m3(gsp.extract(blk_in_pair) >> sc_sh);
                let us = unpack_ue5m3(usp.extract(blk_in_pair) >> sc_sh);

                let mut gd = 0.0f32;
                let mut ud = 0.0f32;
                let mut sum_x_v = Vector::<f32, Const<4>>::new(0.0f32);

                #[unroll]
                for half in 0..2usize {
                    let w_idx = blk_in_pair * 2usize + half;
                    let gh = ghv.extract(w_idx);
                    let gl = glv.extract(w_idx);
                    let uh = uhv.extract(w_idx);
                    let ul = ulv.extract(w_idx);
                    let xb = (p_idx * 2usize + blk_in_pair) * 8usize + half * 4usize;

                    #[unroll]
                    for k4 in 0..4usize {
                        let xv = x_rot[xb + k4];
                        sum_x_v = sum_x_v + xv;
                        let sh8 = (k4 * 8usize) as u32;
                        gd = uprog24_dot4_scalar(gh >> sh8, gl >> sh8, xv, gd);
                        ud = uprog24_dot4_scalar(uh >> sh8, ul >> sh8, xv, ud);
                    }
                }

                let bias = 7.5f32 * hsum_vec4(sum_x_v);
                g_acc = fma(gs, gd - bias, g_acc);
                u_acc = fma(us, ud - bias, u_acc);
            }
            p_idx += stride;
        }
    }

    let g = plane_sum(g_acc);
    let u = plane_sum(u_acc);
    if UNIT_POS_PLANE == 0u32 && row < rows_u {
        out[row] = metal_mlp_act(g, u, act_kind);
    }
}

/// Launch single-launch fused Metal `U_PROG24` (`DQ4`) `gate + up + SwiGLU/GeGLU` decode GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog24_gate_up_act_metal(
    dev: &Device,
    g_hi: &GpuBuffer,
    g_lo: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_hi: &GpuBuffer,
    u_lo: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    act: MetalMlpAct,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || !cols.is_multiple_of(64)
        || !g_hi.len.is_multiple_of(4)
        || !g_lo.len.is_multiple_of(4)
        || !g_scales.len.is_multiple_of(2)
        || !u_hi.len.is_multiple_of(4)
        || !u_lo.len.is_multiple_of(4)
        || !u_scales.len.is_multiple_of(2)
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
    let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows, cdim);
    unsafe {
        gemv_uprog24_gate_up_act_metal_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            g_hi.as_vec4_arg(),
            g_lo.as_vec4_arg(),
            g_scales.as_vec2_arg(),
            u_hi.as_vec4_arg(),
            u_lo.as_vec4_arg(),
            u_scales.as_vec2_arg(),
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

/// Apple Silicon single-launch fused `U_SPQ3_LDLQ` (`DQ3X`) `gate + up + SwiGLU/GeGLU` decode
/// GEMV (`rpp=2` = 2 output rows / 4 weight rows per Wave32 simdgroup with 64-bit `uint2` Row-Quad
/// loads, 128-bit `float4` `x_rot` shared across all 4 weight rows, and all 32 lanes active for
/// fused BF16 sparse outliers: 5 launches -> 1 launch).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uspq3_gate_up_act_metal_kernel(
    g_b2: &[Vector<u32, Const<2>>],
    g_b1: &[Vector<u32, Const<2>>],
    g_scales: &[u32],
    g_outliers: &[u32],
    u_b2: &[Vector<u32, Const<2>>],
    u_b1: &[Vector<u32, Const<2>>],
    u_scales: &[u32],
    u_outliers: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    x_rot_s: &[f32],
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
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;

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
            for half in 0..2usize {
                let gh = g_b2[(base * 2usize + half) * 2usize + pair];
                let uh = u_b2[(base * 2usize + half) * 2usize + pair];
                let gh0 = gh.extract(0usize);
                let gh1 = gh.extract(1usize);
                let uh0 = uh.extract(0usize);
                let uh1 = uh.extract(1usize);
                let xb = b_idx * 8usize + half * 4usize;
                let half_bit_base = half * 16usize;

                #[unroll]
                for k4 in 0..4usize {
                    let xv = x_rot[xb + k4];
                    sum_x += hsum_vec4(xv);
                    let sh2 = (k4 * 8usize) as u32;
                    let sh1 = (half_bit_base + k4 * 4usize) as u32;
                    gd0 = dot4_u3_scalar(gh0 >> sh2, gm0 >> sh1, xv, gd0);
                    gd1 = dot4_u3_scalar(gh1 >> sh2, gm1 >> sh1, xv, gd1);
                    ud0 = dot4_u3_scalar(uh0 >> sh2, um0 >> sh1, xv, ud0);
                    ud1 = dot4_u3_scalar(uh1 >> sh2, um1 >> sh1, xv, ud1);
                }
            }

            let bias = 3.5f32 * sum_x;
            g0 = fma(gs0, gd0 - bias, g0);
            g1 = fma(gs1, gd1 - bias, g1);
            u0 = fma(us0, ud0 - bias, u0);
            u1 = fma(us1, ud1 - bias, u1);
            b_idx += stride;
        }

        // Branchless coalesced 128-byte outlier loads across all 32 lanes (row0 + row1 simultaneously).
        let is_r1 = lane >= 16usize;
        let r_ol = select(is_r1, row1, row0);
        let k_ol = lane & 15usize;
        if r_ol < rows_u {
            let eg = g_outliers[r_ol * 16usize + k_ol];
            let cg = (eg & 0xFFFFu32) as usize;
            let dg = unpack_bf16_hi(eg);
            let cg_safe = select(cg < cols_u, cg, 0usize);
            let vg = select(cg < cols_u && dg != 0.0f32, dg * x_rot_s[cg_safe], 0.0f32);
            g0 += select(is_r1, 0.0f32, vg);
            g1 += select(is_r1, vg, 0.0f32);

            let eu = u_outliers[r_ol * 16usize + k_ol];
            let cu = (eu & 0xFFFFu32) as usize;
            let du = unpack_bf16_hi(eu);
            let cu_safe = select(cu < cols_u, cu, 0usize);
            let vu = select(cu < cols_u && du != 0.0f32, du * x_rot_s[cu_safe], 0.0f32);
            u0 += select(is_r1, 0.0f32, vu);
            u1 += select(is_r1, vu, 0.0f32);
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

/// Apple Silicon single-launch fused `U_SPQ3_LDLQ` (`DQ3X`) `gate + up + SwiGLU/GeGLU` decode
/// GEMV (`rpp=4` = 1 full Row-Quad / 4 output rows / 8 weight rows per Wave32 simdgroup with
/// 128-bit `uint4` coalesced Row-Quad loads and 8× `x_rot` reuse).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_uspq3_rowquad_gate_up_act_metal_kernel(
    g_b2: &[Vector<u32, Const<4>>],
    g_b1: &[Vector<u32, Const<4>>],
    g_scales: &[u32],
    g_outliers: &[u32],
    u_b2: &[Vector<u32, Const<4>>],
    u_b1: &[Vector<u32, Const<4>>],
    u_scales: &[u32],
    u_outliers: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    x_rot_s: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] act_kind: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let rq = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;

    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut g2 = 0.0f32;
    let mut g3 = 0.0f32;
    let mut u0 = 0.0f32;
    let mut u1 = 0.0f32;
    let mut u2 = 0.0f32;
    let mut u3 = 0.0f32;

    if row0 < rows_u {
        let mut b_idx = lane;
        while b_idx < bpr {
            let base = rq * bpr + b_idx;
            let gsw = g_scales[base];
            let usw = u_scales[base];
            let gs0 = unpack_ue5m3(gsw);
            let gs1 = unpack_ue5m3(gsw >> 8u32);
            let gs2 = unpack_ue5m3(gsw >> 16u32);
            let gs3 = unpack_ue5m3(gsw >> 24u32);
            let us0 = unpack_ue5m3(usw);
            let us1 = unpack_ue5m3(usw >> 8u32);
            let us2 = unpack_ue5m3(usw >> 16u32);
            let us3 = unpack_ue5m3(usw >> 24u32);

            let gm = g_b1[base];
            let um = u_b1[base];
            let gm0 = gm.extract(0usize);
            let gm1 = gm.extract(1usize);
            let gm2 = gm.extract(2usize);
            let gm3 = gm.extract(3usize);
            let um0 = um.extract(0usize);
            let um1 = um.extract(1usize);
            let um2 = um.extract(2usize);
            let um3 = um.extract(3usize);

            let mut gd0 = 0.0f32;
            let mut gd1 = 0.0f32;
            let mut gd2 = 0.0f32;
            let mut gd3 = 0.0f32;
            let mut ud0 = 0.0f32;
            let mut ud1 = 0.0f32;
            let mut ud2 = 0.0f32;
            let mut ud3 = 0.0f32;
            let mut sum_x = 0.0f32;

            #[unroll]
            for half in 0..2usize {
                let gh = g_b2[base * 2usize + half];
                let uh = u_b2[base * 2usize + half];
                let gh0 = gh.extract(0usize);
                let gh1 = gh.extract(1usize);
                let gh2 = gh.extract(2usize);
                let gh3 = gh.extract(3usize);
                let uh0 = uh.extract(0usize);
                let uh1 = uh.extract(1usize);
                let uh2 = uh.extract(2usize);
                let uh3 = uh.extract(3usize);
                let xb = b_idx * 8usize + half * 4usize;
                let half_bit_base = half * 16usize;

                #[unroll]
                for k4 in 0..4usize {
                    let xv = x_rot[xb + k4];
                    sum_x += hsum_vec4(xv);
                    let sh2 = (k4 * 8usize) as u32;
                    let sh1 = (half_bit_base + k4 * 4usize) as u32;
                    gd0 = dot4_u3_scalar(gh0 >> sh2, gm0 >> sh1, xv, gd0);
                    gd1 = dot4_u3_scalar(gh1 >> sh2, gm1 >> sh1, xv, gd1);
                    gd2 = dot4_u3_scalar(gh2 >> sh2, gm2 >> sh1, xv, gd2);
                    gd3 = dot4_u3_scalar(gh3 >> sh2, gm3 >> sh1, xv, gd3);
                    ud0 = dot4_u3_scalar(uh0 >> sh2, um0 >> sh1, xv, ud0);
                    ud1 = dot4_u3_scalar(uh1 >> sh2, um1 >> sh1, xv, ud1);
                    ud2 = dot4_u3_scalar(uh2 >> sh2, um2 >> sh1, xv, ud2);
                    ud3 = dot4_u3_scalar(uh3 >> sh2, um3 >> sh1, xv, ud3);
                }
            }

            let bias = 3.5f32 * sum_x;
            g0 = fma(gs0, gd0 - bias, g0);
            g1 = fma(gs1, gd1 - bias, g1);
            g2 = fma(gs2, gd2 - bias, g2);
            g3 = fma(gs3, gd3 - bias, g3);
            u0 = fma(us0, ud0 - bias, u0);
            u1 = fma(us1, ud1 - bias, u1);
            u2 = fma(us2, ud2 - bias, u2);
            u3 = fma(us3, ud3 - bias, u3);
            b_idx += stride;
        }

        // Branchless coalesced 128-byte outlier loads: pass 0 = (row0, row1), pass 1 = (row2, row3).
        let is_hi = lane >= 16usize;
        let k_ol = lane & 15usize;
        let r_a = select(is_hi, row0 + 1usize, row0);
        if r_a < rows_u {
            let eg = g_outliers[r_a * 16usize + k_ol];
            let cg = (eg & 0xFFFFu32) as usize;
            let dg = unpack_bf16_hi(eg);
            let vg = select(
                cg < cols_u && dg != 0.0f32,
                dg * x_rot_s[select(cg < cols_u, cg, 0usize)],
                0.0f32,
            );
            g0 += select(is_hi, 0.0f32, vg);
            g1 += select(is_hi, vg, 0.0f32);

            let eu = u_outliers[r_a * 16usize + k_ol];
            let cu = (eu & 0xFFFFu32) as usize;
            let du = unpack_bf16_hi(eu);
            let vu = select(
                cu < cols_u && du != 0.0f32,
                du * x_rot_s[select(cu < cols_u, cu, 0usize)],
                0.0f32,
            );
            u0 += select(is_hi, 0.0f32, vu);
            u1 += select(is_hi, vu, 0.0f32);
        }
        let r_b = select(is_hi, row0 + 3usize, row0 + 2usize);
        if r_b < rows_u {
            let eg = g_outliers[r_b * 16usize + k_ol];
            let cg = (eg & 0xFFFFu32) as usize;
            let dg = unpack_bf16_hi(eg);
            let vg = select(
                cg < cols_u && dg != 0.0f32,
                dg * x_rot_s[select(cg < cols_u, cg, 0usize)],
                0.0f32,
            );
            g2 += select(is_hi, 0.0f32, vg);
            g3 += select(is_hi, vg, 0.0f32);

            let eu = u_outliers[r_b * 16usize + k_ol];
            let cu = (eu & 0xFFFFu32) as usize;
            let du = unpack_bf16_hi(eu);
            let vu = select(
                cu < cols_u && du != 0.0f32,
                du * x_rot_s[select(cu < cols_u, cu, 0usize)],
                0.0f32,
            );
            u2 += select(is_hi, 0.0f32, vu);
            u3 += select(is_hi, vu, 0.0f32);
        }
    }

    let fg0 = plane_sum(g0);
    let fu0 = plane_sum(u0);
    let fg1 = plane_sum(g1);
    let fu1 = plane_sum(u1);
    let fg2 = plane_sum(g2);
    let fu2 = plane_sum(u2);
    let fg3 = plane_sum(g3);
    let fu3 = plane_sum(u3);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = metal_mlp_act(fg0, fu0, act_kind);
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = metal_mlp_act(fg1, fu1, act_kind);
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = metal_mlp_act(fg2, fu2, act_kind);
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = metal_mlp_act(fg3, fu3, act_kind);
        }
    }
}

/// Launch single-launch fused Metal `U_SPQ3_LDLQ` (`DQ3X`) `gate + up + SwiGLU/GeGLU` decode GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uspq3_gate_up_act_metal(
    dev: &Device,
    g_b2: &GpuBuffer,
    g_b1: &GpuBuffer,
    g_scales: &GpuBuffer,
    g_outliers: &GpuBuffer,
    u_b2: &GpuBuffer,
    u_b1: &GpuBuffer,
    u_scales: &GpuBuffer,
    u_outliers: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    act: MetalMlpAct,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || !cols.is_multiple_of(32)
        || !g_b2.len.is_multiple_of(4)
        || !g_b1.len.is_multiple_of(4)
        || !u_b2.len.is_multiple_of(4)
        || !u_b1.len.is_multiple_of(4)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let (enabled, rpp_override, cdim_override) = metal_dq_gemv_cfg();
    if !enabled {
        return false;
    }
    #[cfg(test)]
    let rpp = {
        let ov = TEST_DQ3X_FUSED_RPP.load(std::sync::atomic::Ordering::Relaxed);
        if ov == 2 || ov == 4 {
            ov
        } else {
            rpp_override.unwrap_or(2)
        }
    };
    #[cfg(not(test))]
    let rpp = rpp_override.unwrap_or(2);
    let cdim = metal_gemv_cdim_for_tier(
        rows,
        dev.profile.estimated_bandwidth_gbs,
        dev.profile.last_level_cache_bytes,
        cdim_override,
    );
    if rpp == 4 {
        let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(4), cdim);
        unsafe {
            gemv_uspq3_rowquad_gate_up_act_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                g_b2.as_vec4_arg(),
                g_b1.as_vec4_arg(),
                g_scales.as_arg(),
                g_outliers.as_arg(),
                u_b2.as_vec4_arg(),
                u_b1.as_vec4_arg(),
                u_scales.as_arg(),
                u_outliers.as_arg(),
                x_rot.as_vec4_arg(),
                x_rot.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
                act as u32,
            );
        }
    } else {
        let (cube_dim, cubes_x, cubes_y) = rq_grid_cdim(dev, rows.div_ceil(2), cdim);
        unsafe {
            gemv_uspq3_gate_up_act_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                g_b2.as_vec2_arg(),
                g_b1.as_vec2_arg(),
                g_scales.as_arg(),
                g_outliers.as_arg(),
                u_b2.as_vec2_arg(),
                u_b1.as_vec2_arg(),
                u_scales.as_arg(),
                u_outliers.as_arg(),
                x_rot.as_vec4_arg(),
                x_rot.as_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                cubes_x,
                act as u32,
            );
        }
    }
    dev.record_launch();
    true
}
