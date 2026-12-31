use super::*;

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_uprog24_cmma8_gate_up_swiglu_strip(
    sh_out_g: &mut Shared<[f32]>,
    sh_out_u: &mut Shared<[f32]>,
    out: &mut [f32],
    gm_mat: &cmma::Matrix<f32>,
    um_mat: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    b_tile: usize,
    r_base: usize,
    batch_u: usize,
    rows_u: usize,
    #[comptime] fuse_fwht: bool,
) {
    let sh_base = p * 64usize;
    cmma::store(
        sh_out_g.slice_mut(sh_base, sh_base + 64usize),
        gm_mat,
        8u32,
        MatrixLayout::RowMajor,
    );
    cmma::store(
        sh_out_u.slice_mut(sh_base, sh_base + 64usize),
        um_mat,
        8u32,
        MatrixLayout::RowMajor,
    );
    if comptime!(fuse_fwht) {
        sync_cube();
        let lane_u32 = lane as u32;
        let src_p = lane / 8usize;
        let src_c = lane % 8usize;
        #[unroll]
        for pass in 0..2usize {
            let tok = p * 2usize + pass;
            let gm = b_tile + tok;
            if gm < batch_u {
                let idx = src_p * 64usize + tok * 8usize + src_c;
                let gv = sh_out_g[idx];
                let uv = sh_out_u[idx];
                let val = (gv / (1.0f32 + f32::exp(-gv))) * uv;
                let rv = shuffle_fwht32_lane(val, lane_u32);
                out[gm * rows_u + r_base + lane] = rv;
            }
        }
        sync_cube();
    } else {
        sync_plane();
        let r_tile = r_base + p * 8usize;
        let mut idx = lane;
        while idx < 64usize {
            let gm = b_tile + (idx / 8usize);
            let gn = r_tile + (idx % 8usize);
            if gm < batch_u && gn < rows_u {
                let gv = sh_out_g[sh_base + idx];
                let uv = sh_out_u[sh_base + idx];
                out[gm * rows_u + gn] = (gv / (1.0f32 + f32::exp(-gv))) * uv;
            }
            idx += 32usize;
        }
        sync_plane();
    }
}

/// 4-simdgroup (`128t`, `15.5 KiB` shmem <= `16 KiB` -> 2 TGs/core on Apple Silicon) fused
/// `U_PROG24` Gate + Up + SwiGLU (+ optional fused `FWHT_32`) Apple CMMA `8x8x8` kernel
/// (`BM=32`, `BN=32`, `BK=64`). Loads `x_rot` once per K-pair, uses coalesced `vec2<u32>`
/// weight loads with `f16x4` threadgroup stores, and eliminates intermediate `gate`/`up` DRAM
/// round-trips (plus the separate `fwht_rows_block32` launch when `fuse_fwht == true`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_uprog24_gate_up_swiglu_cmma8_4sg_bk64_metal_kernel(
    g_hi: &[Vector<u32, Const<2>>],
    g_lo: &[Vector<u32, Const<2>>],
    g_sc: &[u32],
    u_hi: &[Vector<u32, Const<2>>],
    u_lo: &[Vector<u32, Const<2>>],
    u_sc: &[u32],
    x_rot: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    batch: u32,
    #[comptime] fuse_fwht: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = crate::kernels::gemm::swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 32usize;
    let b_base = (swz / n_tiles) * 32usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let bpr = cols_u / 32usize;
    let k_pairs = cols_u / 64usize;
    let vec4_cols = cols_u / 4usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2304usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_out_g = Shared::<[f32]>::new_slice(256usize);
    let mut sh_out_u = Shared::<[f32]>::new_slice(256usize);

    let g0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g1 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g2 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let g3 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u1 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u2 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let u3 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a2 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a3 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut bg = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut bu = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };

    let is_up = tid >= 64usize;
    let lt = tid & 63usize;
    let w_r = lt / 2usize;
    let w_kc = lt % 2usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let rq = gr / 4usize;
    let sc_sh = ((gr & 3usize) * 8usize) as u32;
    let sh_w_off_v4 = (select(is_up, 32usize, 0usize) + w_r) * 18usize + w_kc * 8usize;
    let g_row_off = (p * 8usize) * 72usize;
    let u_row_off = (32usize + p * 8usize) * 72usize;

    for blk_pair in 0..k_pairs {
        crate::kernels::gemm::cmma8_load_x_32x64_128t(
            x_rot, &mut sh_x, tid, blk_pair, b_base, batch_u, vec4_cols, 1.0f32,
        );
        let blk = blk_pair * 2usize + w_kc;
        let sh_w_v4 = sh_w.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
        if row_valid {
            let sc_word = if is_up {
                u_sc[rq * bpr + blk]
            } else {
                g_sc[rq * bpr + blk]
            };
            let s = unpack_ue5m3(sc_word >> sc_sh);
            let bias = -7.5f32 * s;
            let bp = gr * bpr + blk;
            let (hv, lv) = if is_up {
                (u_hi[bp], u_lo[bp])
            } else {
                (g_hi[bp], g_lo[bp])
            };
            #[unroll]
            for half in 0..2usize {
                let h = hv.extract(half);
                let l = lv.extract(half);
                let dst_v4 = sh_w_off_v4 + half * 4usize;
                #[unroll]
                for q in 0..4usize {
                    let mut v = Vector::<f16, Const<4>>::empty();
                    #[unroll]
                    for j in 0..4usize {
                        let sh = ((q * 4usize + j) * 2usize) as u32;
                        let qv = (((h >> sh) & 3u32) << 2u32) | ((l >> sh) & 3u32);
                        v.insert(
                            j,
                            f16::cast_from(fma(u4_to_f32_unsigned_magic(qv), s, bias)),
                        );
                    }
                    sh_w_v4[dst_v4 + q] = v;
                }
            }
        } else {
            let z = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));
            #[unroll]
            for q in 0..8usize {
                sh_w_v4[sh_w_off_v4 + q] = z;
            }
        }
        sync_cube();

        #[unroll]
        for k_sub in 0..8usize {
            let k_off = k_sub * 8usize;
            cmma::load(&mut a0, sh_x.slice(k_off, 2304usize), 72u32);
            cmma::load(
                &mut a1,
                sh_x.slice(8usize * 72usize + k_off, 2304usize),
                72u32,
            );
            cmma::load(
                &mut a2,
                sh_x.slice(16usize * 72usize + k_off, 2304usize),
                72u32,
            );
            cmma::load(
                &mut a3,
                sh_x.slice(24usize * 72usize + k_off, 2304usize),
                72u32,
            );
            cmma::load(&mut bg, sh_w.slice(g_row_off + k_off, 4608usize), 72u32);
            cmma::load(&mut bu, sh_w.slice(u_row_off + k_off, 4608usize), 72u32);

            cmma::execute(&a0, &bg, &g0, &g0);
            cmma::execute(&a1, &bg, &g1, &g1);
            cmma::execute(&a2, &bg, &g2, &g2);
            cmma::execute(&a3, &bg, &g3, &g3);
            cmma::execute(&a0, &bu, &u0, &u0);
            cmma::execute(&a1, &bu, &u1, &u1);
            cmma::execute(&a2, &bu, &u2, &u2);
            cmma::execute(&a3, &bu, &u3, &u3);
        }
        sync_cube();
    }

    store_uprog24_cmma8_gate_up_swiglu_strip(
        &mut sh_out_g,
        &mut sh_out_u,
        out,
        &g0,
        &u0,
        p,
        lane,
        b_base,
        r_base,
        batch_u,
        rows_u,
        fuse_fwht,
    );
    store_uprog24_cmma8_gate_up_swiglu_strip(
        &mut sh_out_g,
        &mut sh_out_u,
        out,
        &g1,
        &u1,
        p,
        lane,
        b_base + 8usize,
        r_base,
        batch_u,
        rows_u,
        fuse_fwht,
    );
    store_uprog24_cmma8_gate_up_swiglu_strip(
        &mut sh_out_g,
        &mut sh_out_u,
        out,
        &g2,
        &u2,
        p,
        lane,
        b_base + 16usize,
        r_base,
        batch_u,
        rows_u,
        fuse_fwht,
    );
    store_uprog24_cmma8_gate_up_swiglu_strip(
        &mut sh_out_g,
        &mut sh_out_u,
        out,
        &g3,
        &u3,
        p,
        lane,
        b_base + 24usize,
        r_base,
        batch_u,
        rows_u,
        fuse_fwht,
    );
}
