use super::super::*;
use super::moe_shuffle_fwht32_lane;
use crate::kernels::quant::unpack_ue5m3;

/// Sparse multi-token grouped Stage 1 GEMV for `U_PROG24` (`B = 2..wmma_min-1`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(crate) fn moe_gate_up_uprog24_sparse_tile16_kernel(
    gate_hi: &[u32],
    gate_lo: &[u32],
    gate_sc: &[u32],
    up_hi: &[u32],
    up_lo: &[u32],
    up_sc: &[u32],
    x_rot: &[f32],
    tile_meta: &[u32],
    tile_count: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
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
    let plane_in_cube = PLANE_POS as usize;
    let n_planes = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let rq = (CUBE_POS_X as usize) * n_planes + plane_in_cube;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 32usize;

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let mut sh_fwht = Shared::<[f32]>::new_slice(32usize);

    let mut p0 = 0usize;
    while p0 < cnt {
        let rem = cnt - p0;
        let sub = if rem >= 4usize { 4usize } else { rem };
        let t0 = tile_meta[tm + 2usize + p0 * 2usize] as usize;
        let k0 = tile_meta[tm + 3usize + p0 * 2usize] as usize;
        let t1 = if sub >= 2usize {
            tile_meta[tm + 4usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k1 = if sub >= 2usize {
            tile_meta[tm + 5usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let t2 = if sub >= 3usize {
            tile_meta[tm + 6usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k2 = if sub >= 3usize {
            tile_meta[tm + 7usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let t3 = if sub == 4usize {
            tile_meta[tm + 8usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k3 = if sub == 4usize {
            tile_meta[tm + 9usize + p0 * 2usize] as usize
        } else {
            0usize
        };

        let mut g00 = 0.0f32;
        let mut g01 = 0.0f32;
        let mut g02 = 0.0f32;
        let mut g03 = 0.0f32;
        let mut g10 = 0.0f32;
        let mut g11 = 0.0f32;
        let mut g12 = 0.0f32;
        let mut g13 = 0.0f32;
        let mut g20 = 0.0f32;
        let mut g21 = 0.0f32;
        let mut g22 = 0.0f32;
        let mut g23 = 0.0f32;
        let mut g30 = 0.0f32;
        let mut g31 = 0.0f32;
        let mut g32 = 0.0f32;
        let mut g33 = 0.0f32;
        let mut u00 = 0.0f32;
        let mut u01 = 0.0f32;
        let mut u02 = 0.0f32;
        let mut u03 = 0.0f32;
        let mut u10 = 0.0f32;
        let mut u11 = 0.0f32;
        let mut u12 = 0.0f32;
        let mut u13 = 0.0f32;
        let mut u20 = 0.0f32;
        let mut u21 = 0.0f32;
        let mut u22 = 0.0f32;
        let mut u23 = 0.0f32;
        let mut u30 = 0.0f32;
        let mut u31 = 0.0f32;
        let mut u32 = 0.0f32;
        let mut u33 = 0.0f32;

        if row0 < dff_u {
            let r0_off = row0 * bpr * 2usize;
            let r1_off = if row0 + 1usize < dff_u {
                (row0 + 1usize) * bpr * 2usize
            } else {
                r0_off
            };
            let r2_off = if row0 + 2usize < dff_u {
                (row0 + 2usize) * bpr * 2usize
            } else {
                r0_off
            };
            let r3_off = if row0 + 3usize < dff_u {
                (row0 + 3usize) * bpr * 2usize
            } else {
                r0_off
            };

            let mut b_idx = lane;
            while b_idx < bpr {
                let g_sp = gate_sc[sc_base + rq * bpr + b_idx];
                let u_sp = up_sc[sc_base + rq * bpr + b_idx];
                let gs0 = unpack_ue5m3(g_sp);
                let gs1 = unpack_ue5m3(g_sp >> 8u32);
                let gs2 = unpack_ue5m3(g_sp >> 16u32);
                let gs3 = unpack_ue5m3(g_sp >> 24u32);
                let us0 = unpack_ue5m3(u_sp);
                let us1 = unpack_ue5m3(u_sp >> 8u32);
                let us2 = unpack_ue5m3(u_sp >> 16u32);
                let us3 = unpack_ue5m3(u_sp >> 24u32);

                let mut dg00 = 0.0f32;
                let mut dg01 = 0.0f32;
                let mut dg02 = 0.0f32;
                let mut dg03 = 0.0f32;
                let mut dg10 = 0.0f32;
                let mut dg11 = 0.0f32;
                let mut dg12 = 0.0f32;
                let mut dg13 = 0.0f32;
                let mut dg20 = 0.0f32;
                let mut dg21 = 0.0f32;
                let mut dg22 = 0.0f32;
                let mut dg23 = 0.0f32;
                let mut dg30 = 0.0f32;
                let mut dg31 = 0.0f32;
                let mut dg32 = 0.0f32;
                let mut dg33 = 0.0f32;
                let mut du00 = 0.0f32;
                let mut du01 = 0.0f32;
                let mut du02 = 0.0f32;
                let mut du03 = 0.0f32;
                let mut du10 = 0.0f32;
                let mut du11 = 0.0f32;
                let mut du12 = 0.0f32;
                let mut du13 = 0.0f32;
                let mut du20 = 0.0f32;
                let mut du21 = 0.0f32;
                let mut du22 = 0.0f32;
                let mut du23 = 0.0f32;
                let mut du30 = 0.0f32;
                let mut du31 = 0.0f32;
                let mut du32 = 0.0f32;
                let mut du33 = 0.0f32;
                let mut sx0 = 0.0f32;
                let mut sx1 = 0.0f32;
                let mut sx2 = 0.0f32;
                let mut sx3 = 0.0f32;

                for half in 0..2usize {
                    let bp_off = b_idx * 2usize + half;
                    let mut gh0 = gate_hi[bp_base + r0_off + bp_off];
                    let mut gl0 = gate_lo[bp_base + r0_off + bp_off];
                    let mut gh1 = gate_hi[bp_base + r1_off + bp_off];
                    let mut gl1 = gate_lo[bp_base + r1_off + bp_off];
                    let mut gh2 = gate_hi[bp_base + r2_off + bp_off];
                    let mut gl2 = gate_lo[bp_base + r2_off + bp_off];
                    let mut gh3 = gate_hi[bp_base + r3_off + bp_off];
                    let mut gl3 = gate_lo[bp_base + r3_off + bp_off];

                    let mut uh0 = up_hi[bp_base + r0_off + bp_off];
                    let mut ul0 = up_lo[bp_base + r0_off + bp_off];
                    let mut uh1 = up_hi[bp_base + r1_off + bp_off];
                    let mut ul1 = up_lo[bp_base + r1_off + bp_off];
                    let mut uh2 = up_hi[bp_base + r2_off + bp_off];
                    let mut ul2 = up_lo[bp_base + r2_off + bp_off];
                    let mut uh3 = up_hi[bp_base + r3_off + bp_off];
                    let mut ul3 = up_lo[bp_base + r3_off + bp_off];

                    let k_base = b_idx * 32usize + half * 16usize;
                    for i in 0..16usize {
                        let gw0 = f32::cast_from(((gh0 & 3u32) << 2u32) | (gl0 & 3u32));
                        let gw1 = f32::cast_from(((gh1 & 3u32) << 2u32) | (gl1 & 3u32));
                        let gw2 = f32::cast_from(((gh2 & 3u32) << 2u32) | (gl2 & 3u32));
                        let gw3 = f32::cast_from(((gh3 & 3u32) << 2u32) | (gl3 & 3u32));
                        let uw0 = f32::cast_from(((uh0 & 3u32) << 2u32) | (ul0 & 3u32));
                        let uw1 = f32::cast_from(((uh1 & 3u32) << 2u32) | (ul1 & 3u32));
                        let uw2 = f32::cast_from(((uh2 & 3u32) << 2u32) | (ul2 & 3u32));
                        let uw3 = f32::cast_from(((uh3 & 3u32) << 2u32) | (ul3 & 3u32));

                        let xv0 = x_rot[t0 * h_u + k_base + i];
                        sx0 += xv0;
                        dg00 = fma(gw0, xv0, dg00);
                        dg10 = fma(gw1, xv0, dg10);
                        dg20 = fma(gw2, xv0, dg20);
                        dg30 = fma(gw3, xv0, dg30);
                        du00 = fma(uw0, xv0, du00);
                        du10 = fma(uw1, xv0, du10);
                        du20 = fma(uw2, xv0, du20);
                        du30 = fma(uw3, xv0, du30);

                        if sub >= 2usize {
                            let xv1 = x_rot[t1 * h_u + k_base + i];
                            sx1 += xv1;
                            dg01 = fma(gw0, xv1, dg01);
                            dg11 = fma(gw1, xv1, dg11);
                            dg21 = fma(gw2, xv1, dg21);
                            dg31 = fma(gw3, xv1, dg31);
                            du01 = fma(uw0, xv1, du01);
                            du11 = fma(uw1, xv1, du11);
                            du21 = fma(uw2, xv1, du21);
                            du31 = fma(uw3, xv1, du31);
                        }
                        if sub >= 3usize {
                            let xv2 = x_rot[t2 * h_u + k_base + i];
                            sx2 += xv2;
                            dg02 = fma(gw0, xv2, dg02);
                            dg12 = fma(gw1, xv2, dg12);
                            dg22 = fma(gw2, xv2, dg22);
                            dg32 = fma(gw3, xv2, dg32);
                            du02 = fma(uw0, xv2, du02);
                            du12 = fma(uw1, xv2, du12);
                            du22 = fma(uw2, xv2, du22);
                            du32 = fma(uw3, xv2, du32);
                        }
                        if sub == 4usize {
                            let xv3 = x_rot[t3 * h_u + k_base + i];
                            sx3 += xv3;
                            dg03 = fma(gw0, xv3, dg03);
                            dg13 = fma(gw1, xv3, dg13);
                            dg23 = fma(gw2, xv3, dg23);
                            dg33 = fma(gw3, xv3, dg33);
                            du03 = fma(uw0, xv3, du03);
                            du13 = fma(uw1, xv3, du13);
                            du23 = fma(uw2, xv3, du23);
                            du33 = fma(uw3, xv3, du33);
                        }

                        gh0 >>= 2u32;
                        gl0 >>= 2u32;
                        gh1 >>= 2u32;
                        gl1 >>= 2u32;
                        gh2 >>= 2u32;
                        gl2 >>= 2u32;
                        gh3 >>= 2u32;
                        gl3 >>= 2u32;
                        uh0 >>= 2u32;
                        ul0 >>= 2u32;
                        uh1 >>= 2u32;
                        ul1 >>= 2u32;
                        uh2 >>= 2u32;
                        ul2 >>= 2u32;
                        uh3 >>= 2u32;
                        ul3 >>= 2u32;
                    }
                }

                let bx0 = 7.5f32 * sx0;
                g00 = fma(gs0, dg00 - bx0, g00);
                g10 = fma(gs1, dg10 - bx0, g10);
                g20 = fma(gs2, dg20 - bx0, g20);
                g30 = fma(gs3, dg30 - bx0, g30);
                u00 = fma(us0, du00 - bx0, u00);
                u10 = fma(us1, du10 - bx0, u10);
                u20 = fma(us2, du20 - bx0, u20);
                u30 = fma(us3, du30 - bx0, u30);
                if sub >= 2usize {
                    let bx1 = 7.5f32 * sx1;
                    g01 = fma(gs0, dg01 - bx1, g01);
                    g11 = fma(gs1, dg11 - bx1, g11);
                    g21 = fma(gs2, dg21 - bx1, g21);
                    g31 = fma(gs3, dg31 - bx1, g31);
                    u01 = fma(us0, du01 - bx1, u01);
                    u11 = fma(us1, du11 - bx1, u11);
                    u21 = fma(us2, du21 - bx1, u21);
                    u31 = fma(us3, du31 - bx1, u31);
                }
                if sub >= 3usize {
                    let bx2 = 7.5f32 * sx2;
                    g02 = fma(gs0, dg02 - bx2, g02);
                    g12 = fma(gs1, dg12 - bx2, g12);
                    g22 = fma(gs2, dg22 - bx2, g22);
                    g32 = fma(gs3, dg32 - bx2, g32);
                    u02 = fma(us0, du02 - bx2, u02);
                    u12 = fma(us1, du12 - bx2, u12);
                    u22 = fma(us2, du22 - bx2, u22);
                    u32 = fma(us3, du32 - bx2, u32);
                }
                if sub == 4usize {
                    let bx3 = 7.5f32 * sx3;
                    g03 = fma(gs0, dg03 - bx3, g03);
                    g13 = fma(gs1, dg13 - bx3, g13);
                    g23 = fma(gs2, dg23 - bx3, g23);
                    g33 = fma(gs3, dg33 - bx3, g33);
                    u03 = fma(us0, du03 - bx3, u03);
                    u13 = fma(us1, du13 - bx3, u13);
                    u23 = fma(us2, du23 - bx3, u23);
                    u33 = fma(us3, du33 - bx3, u33);
                }
                b_idx += stride;
            }
        }

        let sg00 = plane_sum(g00);
        let sg10 = plane_sum(g10);
        let sg20 = plane_sum(g20);
        let sg30 = plane_sum(g30);
        let su00 = plane_sum(u00);
        let su10 = plane_sum(u10);
        let su20 = plane_sum(u20);
        let su30 = plane_sum(u30);
        let sg01 = plane_sum(g01);
        let sg11 = plane_sum(g11);
        let sg21 = plane_sum(g21);
        let sg31 = plane_sum(g31);
        let su01 = plane_sum(u01);
        let su11 = plane_sum(u11);
        let su21 = plane_sum(u21);
        let su31 = plane_sum(u31);
        let sg02 = plane_sum(g02);
        let sg12 = plane_sum(g12);
        let sg22 = plane_sum(g22);
        let sg32 = plane_sum(g32);
        let su02 = plane_sum(u02);
        let su12 = plane_sum(u12);
        let su22 = plane_sum(u22);
        let su32 = plane_sum(u32);
        let sg03 = plane_sum(g03);
        let sg13 = plane_sum(g13);
        let sg23 = plane_sum(g23);
        let sg33 = plane_sum(g33);
        let su03 = plane_sum(u03);
        let su13 = plane_sum(u13);
        let su23 = plane_sum(u23);
        let su33 = plane_sum(u33);

        if comptime!(fuse_fwht) {
            let block_row0 = (CUBE_POS_X as usize) * 32usize;
            let sl0 = (t0 * ku + k0) * dff_u + block_row0;
            if lane == 0usize {
                let p_off = plane_in_cube * 4usize;
                if row0 < dff_u {
                    sh_fwht[p_off] = moe_act_val(sg00, su00, alpha, limit, act_kind);
                }
                if row0 + 1usize < dff_u {
                    sh_fwht[p_off + 1usize] = moe_act_val(sg10, su10, alpha, limit, act_kind);
                }
                if row0 + 2usize < dff_u {
                    sh_fwht[p_off + 2usize] = moe_act_val(sg20, su20, alpha, limit, act_kind);
                }
                if row0 + 3usize < dff_u {
                    sh_fwht[p_off + 3usize] = moe_act_val(sg30, su30, alpha, limit, act_kind);
                }
            }
            sync_cube();
            if tid < 32usize && block_row0 + tid < dff_u {
                act_out[sl0 + tid] = moe_shuffle_fwht32_lane(sh_fwht[tid], tid as u32);
            }
            sync_cube();
            if sub >= 2usize {
                let sl1 = (t1 * ku + k1) * dff_u + block_row0;
                if lane == 0usize {
                    let p_off = plane_in_cube * 4usize;
                    if row0 < dff_u {
                        sh_fwht[p_off] = moe_act_val(sg01, su01, alpha, limit, act_kind);
                    }
                    if row0 + 1usize < dff_u {
                        sh_fwht[p_off + 1usize] = moe_act_val(sg11, su11, alpha, limit, act_kind);
                    }
                    if row0 + 2usize < dff_u {
                        sh_fwht[p_off + 2usize] = moe_act_val(sg21, su21, alpha, limit, act_kind);
                    }
                    if row0 + 3usize < dff_u {
                        sh_fwht[p_off + 3usize] = moe_act_val(sg31, su31, alpha, limit, act_kind);
                    }
                }
                sync_cube();
                if tid < 32usize && block_row0 + tid < dff_u {
                    act_out[sl1 + tid] = moe_shuffle_fwht32_lane(sh_fwht[tid], tid as u32);
                }
                sync_cube();
            }
            if sub >= 3usize {
                let sl2 = (t2 * ku + k2) * dff_u + block_row0;
                if lane == 0usize {
                    let p_off = plane_in_cube * 4usize;
                    if row0 < dff_u {
                        sh_fwht[p_off] = moe_act_val(sg02, su02, alpha, limit, act_kind);
                    }
                    if row0 + 1usize < dff_u {
                        sh_fwht[p_off + 1usize] = moe_act_val(sg12, su12, alpha, limit, act_kind);
                    }
                    if row0 + 2usize < dff_u {
                        sh_fwht[p_off + 2usize] = moe_act_val(sg22, su22, alpha, limit, act_kind);
                    }
                    if row0 + 3usize < dff_u {
                        sh_fwht[p_off + 3usize] = moe_act_val(sg32, su32, alpha, limit, act_kind);
                    }
                }
                sync_cube();
                if tid < 32usize && block_row0 + tid < dff_u {
                    act_out[sl2 + tid] = moe_shuffle_fwht32_lane(sh_fwht[tid], tid as u32);
                }
                sync_cube();
            }
            if sub == 4usize {
                let sl3 = (t3 * ku + k3) * dff_u + block_row0;
                if lane == 0usize {
                    let p_off = plane_in_cube * 4usize;
                    if row0 < dff_u {
                        sh_fwht[p_off] = moe_act_val(sg03, su03, alpha, limit, act_kind);
                    }
                    if row0 + 1usize < dff_u {
                        sh_fwht[p_off + 1usize] = moe_act_val(sg13, su13, alpha, limit, act_kind);
                    }
                    if row0 + 2usize < dff_u {
                        sh_fwht[p_off + 2usize] = moe_act_val(sg23, su23, alpha, limit, act_kind);
                    }
                    if row0 + 3usize < dff_u {
                        sh_fwht[p_off + 3usize] = moe_act_val(sg33, su33, alpha, limit, act_kind);
                    }
                }
                sync_cube();
                if tid < 32usize && block_row0 + tid < dff_u {
                    act_out[sl3 + tid] = moe_shuffle_fwht32_lane(sh_fwht[tid], tid as u32);
                }
                sync_cube();
            }
        } else if lane == 0usize && row0 < dff_u {
            let sl0 = (t0 * ku + k0) * dff_u + row0;
            act_out[sl0] = moe_act_val(sg00, su00, alpha, limit, act_kind);
            if row0 + 1usize < dff_u {
                act_out[sl0 + 1usize] = moe_act_val(sg10, su10, alpha, limit, act_kind);
            }
            if row0 + 2usize < dff_u {
                act_out[sl0 + 2usize] = moe_act_val(sg20, su20, alpha, limit, act_kind);
            }
            if row0 + 3usize < dff_u {
                act_out[sl0 + 3usize] = moe_act_val(sg30, su30, alpha, limit, act_kind);
            }
            if sub >= 2usize {
                let sl1 = (t1 * ku + k1) * dff_u + row0;
                act_out[sl1] = moe_act_val(sg01, su01, alpha, limit, act_kind);
                if row0 + 1usize < dff_u {
                    act_out[sl1 + 1usize] = moe_act_val(sg11, su11, alpha, limit, act_kind);
                }
                if row0 + 2usize < dff_u {
                    act_out[sl1 + 2usize] = moe_act_val(sg21, su21, alpha, limit, act_kind);
                }
                if row0 + 3usize < dff_u {
                    act_out[sl1 + 3usize] = moe_act_val(sg31, su31, alpha, limit, act_kind);
                }
            }
            if sub >= 3usize {
                let sl2 = (t2 * ku + k2) * dff_u + row0;
                act_out[sl2] = moe_act_val(sg02, su02, alpha, limit, act_kind);
                if row0 + 1usize < dff_u {
                    act_out[sl2 + 1usize] = moe_act_val(sg12, su12, alpha, limit, act_kind);
                }
                if row0 + 2usize < dff_u {
                    act_out[sl2 + 2usize] = moe_act_val(sg22, su22, alpha, limit, act_kind);
                }
                if row0 + 3usize < dff_u {
                    act_out[sl2 + 3usize] = moe_act_val(sg32, su32, alpha, limit, act_kind);
                }
            }
            if sub == 4usize {
                let sl3 = (t3 * ku + k3) * dff_u + row0;
                act_out[sl3] = moe_act_val(sg03, su03, alpha, limit, act_kind);
                if row0 + 1usize < dff_u {
                    act_out[sl3 + 1usize] = moe_act_val(sg13, su13, alpha, limit, act_kind);
                }
                if row0 + 2usize < dff_u {
                    act_out[sl3 + 2usize] = moe_act_val(sg23, su23, alpha, limit, act_kind);
                }
                if row0 + 3usize < dff_u {
                    act_out[sl3 + 3usize] = moe_act_val(sg33, su33, alpha, limit, act_kind);
                }
            }
        }
        p0 += 4usize;
    }
}
/// Sparse multi-token grouped Stage 2 GEMV for `U_PROG24` (`B = 2..wmma_min-1`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(crate) fn moe_down_uprog24_sparse_tile16_kernel(
    down_hi: &[u32],
    down_lo: &[u32],
    down_sc: &[u32],
    act_rot: &[f32],
    tile_meta: &[u32],
    tile_count: &[u32],
    slot_out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    bp_exp_stride: u32,
    sc_exp_stride: u32,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let plane_in_cube = PLANE_POS as usize;
    let n_planes = (CUBE_DIM_X as usize) / (PLANE_DIM as usize);
    let rq = (CUBE_POS_X as usize) * n_planes + plane_in_cube;
    let row0 = rq * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;

    let h_u = h as usize;
    if row0 >= h_u {
        terminate!();
    }
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 32usize;

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;
    let bp_base = exp_id * (bp_exp_stride as usize);
    let sc_base = exp_id * (sc_exp_stride as usize);

    let r0_off = row0 * bpr * 2usize;
    let r1_off = if row0 + 1usize < h_u {
        (row0 + 1usize) * bpr * 2usize
    } else {
        r0_off
    };
    let r2_off = if row0 + 2usize < h_u {
        (row0 + 2usize) * bpr * 2usize
    } else {
        r0_off
    };
    let r3_off = if row0 + 3usize < h_u {
        (row0 + 3usize) * bpr * 2usize
    } else {
        r0_off
    };

    let mut p0 = 0usize;
    while p0 < cnt {
        let rem = cnt - p0;
        let sub = if rem >= 4usize { 4usize } else { rem };
        let t0 = tile_meta[tm + 2usize + p0 * 2usize] as usize;
        let k0 = tile_meta[tm + 3usize + p0 * 2usize] as usize;
        let t1 = if sub >= 2usize {
            tile_meta[tm + 4usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k1 = if sub >= 2usize {
            tile_meta[tm + 5usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let t2 = if sub >= 3usize {
            tile_meta[tm + 6usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k2 = if sub >= 3usize {
            tile_meta[tm + 7usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let t3 = if sub == 4usize {
            tile_meta[tm + 8usize + p0 * 2usize] as usize
        } else {
            0usize
        };
        let k3 = if sub == 4usize {
            tile_meta[tm + 9usize + p0 * 2usize] as usize
        } else {
            0usize
        };

        let sl0 = t0 * ku + k0;
        let sl1 = t1 * ku + k1;
        let sl2 = t2 * ku + k2;
        let sl3 = t3 * ku + k3;

        let mut a00 = 0.0f32;
        let mut a01 = 0.0f32;
        let mut a02 = 0.0f32;
        let mut a03 = 0.0f32;
        let mut a10 = 0.0f32;
        let mut a11 = 0.0f32;
        let mut a12 = 0.0f32;
        let mut a13 = 0.0f32;
        let mut a20 = 0.0f32;
        let mut a21 = 0.0f32;
        let mut a22 = 0.0f32;
        let mut a23 = 0.0f32;
        let mut a30 = 0.0f32;
        let mut a31 = 0.0f32;
        let mut a32 = 0.0f32;
        let mut a33 = 0.0f32;

        let mut b_idx = lane;
        while b_idx < bpr {
            let sp = down_sc[sc_base + rq * bpr + b_idx];
            let s0 = unpack_ue5m3(sp);
            let s1 = unpack_ue5m3(sp >> 8u32);
            let s2 = unpack_ue5m3(sp >> 16u32);
            let s3 = unpack_ue5m3(sp >> 24u32);

            let mut d00 = 0.0f32;
            let mut d01 = 0.0f32;
            let mut d02 = 0.0f32;
            let mut d03 = 0.0f32;
            let mut d10 = 0.0f32;
            let mut d11 = 0.0f32;
            let mut d12 = 0.0f32;
            let mut d13 = 0.0f32;
            let mut d20 = 0.0f32;
            let mut d21 = 0.0f32;
            let mut d22 = 0.0f32;
            let mut d23 = 0.0f32;
            let mut d30 = 0.0f32;
            let mut d31 = 0.0f32;
            let mut d32 = 0.0f32;
            let mut d33 = 0.0f32;
            let mut sx0 = 0.0f32;
            let mut sx1 = 0.0f32;
            let mut sx2 = 0.0f32;
            let mut sx3 = 0.0f32;

            for half in 0..2usize {
                let bp_off = b_idx * 2usize + half;
                let mut h0 = down_hi[bp_base + r0_off + bp_off];
                let mut l0 = down_lo[bp_base + r0_off + bp_off];
                let mut h1 = down_hi[bp_base + r1_off + bp_off];
                let mut l1 = down_lo[bp_base + r1_off + bp_off];
                let mut h2 = down_hi[bp_base + r2_off + bp_off];
                let mut l2 = down_lo[bp_base + r2_off + bp_off];
                let mut h3 = down_hi[bp_base + r3_off + bp_off];
                let mut l3 = down_lo[bp_base + r3_off + bp_off];

                let k_base = b_idx * 32usize + half * 16usize;
                for i in 0..16usize {
                    let w0 = f32::cast_from(((h0 & 3u32) << 2u32) | (l0 & 3u32));
                    let w1 = f32::cast_from(((h1 & 3u32) << 2u32) | (l1 & 3u32));
                    let w2 = f32::cast_from(((h2 & 3u32) << 2u32) | (l2 & 3u32));
                    let w3 = f32::cast_from(((h3 & 3u32) << 2u32) | (l3 & 3u32));

                    let xv0 = act_rot[sl0 * dff_u + k_base + i];
                    sx0 += xv0;
                    d00 = fma(w0, xv0, d00);
                    d10 = fma(w1, xv0, d10);
                    d20 = fma(w2, xv0, d20);
                    d30 = fma(w3, xv0, d30);
                    if sub >= 2usize {
                        let xv1 = act_rot[sl1 * dff_u + k_base + i];
                        sx1 += xv1;
                        d01 = fma(w0, xv1, d01);
                        d11 = fma(w1, xv1, d11);
                        d21 = fma(w2, xv1, d21);
                        d31 = fma(w3, xv1, d31);
                    }
                    if sub >= 3usize {
                        let xv2 = act_rot[sl2 * dff_u + k_base + i];
                        sx2 += xv2;
                        d02 = fma(w0, xv2, d02);
                        d12 = fma(w1, xv2, d12);
                        d22 = fma(w2, xv2, d22);
                        d32 = fma(w3, xv2, d32);
                    }
                    if sub == 4usize {
                        let xv3 = act_rot[sl3 * dff_u + k_base + i];
                        sx3 += xv3;
                        d03 = fma(w0, xv3, d03);
                        d13 = fma(w1, xv3, d13);
                        d23 = fma(w2, xv3, d23);
                        d33 = fma(w3, xv3, d33);
                    }
                    h0 >>= 2u32;
                    l0 >>= 2u32;
                    h1 >>= 2u32;
                    l1 >>= 2u32;
                    h2 >>= 2u32;
                    l2 >>= 2u32;
                    h3 >>= 2u32;
                    l3 >>= 2u32;
                }
            }

            let bx0 = 7.5f32 * sx0;
            a00 = fma(s0, d00 - bx0, a00);
            a10 = fma(s1, d10 - bx0, a10);
            a20 = fma(s2, d20 - bx0, a20);
            a30 = fma(s3, d30 - bx0, a30);
            if sub >= 2usize {
                let bx1 = 7.5f32 * sx1;
                a01 = fma(s0, d01 - bx1, a01);
                a11 = fma(s1, d11 - bx1, a11);
                a21 = fma(s2, d21 - bx1, a21);
                a31 = fma(s3, d31 - bx1, a31);
            }
            if sub >= 3usize {
                let bx2 = 7.5f32 * sx2;
                a02 = fma(s0, d02 - bx2, a02);
                a12 = fma(s1, d12 - bx2, a12);
                a22 = fma(s2, d22 - bx2, a22);
                a32 = fma(s3, d32 - bx2, a32);
            }
            if sub == 4usize {
                let bx3 = 7.5f32 * sx3;
                a03 = fma(s0, d03 - bx3, a03);
                a13 = fma(s1, d13 - bx3, a13);
                a23 = fma(s2, d23 - bx3, a23);
                a33 = fma(s3, d33 - bx3, a33);
            }
            b_idx += stride;
        }

        let r00 = plane_sum(a00);
        let r10 = plane_sum(a10);
        let r20 = plane_sum(a20);
        let r30 = plane_sum(a30);
        let r01 = plane_sum(a01);
        let r11 = plane_sum(a11);
        let r21 = plane_sum(a21);
        let r31 = plane_sum(a31);
        let r02 = plane_sum(a02);
        let r12 = plane_sum(a12);
        let r22 = plane_sum(a22);
        let r32 = plane_sum(a32);
        let r03 = plane_sum(a03);
        let r13 = plane_sum(a13);
        let r23 = plane_sum(a23);
        let r33 = plane_sum(a33);

        if lane == 0usize {
            let ob0 = sl0 * h_u + row0;
            slot_out[ob0] = r00;
            if row0 + 1usize < h_u {
                slot_out[ob0 + 1usize] = r10;
            }
            if row0 + 2usize < h_u {
                slot_out[ob0 + 2usize] = r20;
            }
            if row0 + 3usize < h_u {
                slot_out[ob0 + 3usize] = r30;
            }
            if sub >= 2usize {
                let ob1 = sl1 * h_u + row0;
                slot_out[ob1] = r01;
                if row0 + 1usize < h_u {
                    slot_out[ob1 + 1usize] = r11;
                }
                if row0 + 2usize < h_u {
                    slot_out[ob1 + 2usize] = r21;
                }
                if row0 + 3usize < h_u {
                    slot_out[ob1 + 3usize] = r31;
                }
            }
            if sub >= 3usize {
                let ob2 = sl2 * h_u + row0;
                slot_out[ob2] = r02;
                if row0 + 1usize < h_u {
                    slot_out[ob2 + 1usize] = r12;
                }
                if row0 + 2usize < h_u {
                    slot_out[ob2 + 2usize] = r22;
                }
                if row0 + 3usize < h_u {
                    slot_out[ob2 + 3usize] = r32;
                }
            }
            if sub == 4usize {
                let ob3 = sl3 * h_u + row0;
                slot_out[ob3] = r03;
                if row0 + 1usize < h_u {
                    slot_out[ob3 + 1usize] = r13;
                }
                if row0 + 2usize < h_u {
                    slot_out[ob3 + 2usize] = r23;
                }
                if row0 + 3usize < h_u {
                    slot_out[ob3 + 3usize] = r33;
                }
            }
        }
        p0 += 4usize;
    }
}
