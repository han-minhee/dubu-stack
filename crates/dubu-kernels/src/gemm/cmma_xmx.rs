use super::kquants::decode_q4k_direct_scales_gemm;
use super::swizzle_tile_packed;
use crate::backend::{GpuBuffer, UmaDevice};
use crate::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use half::f16;

// Intel XMX `8x16x16` (`f16 x f16 -> f32`) cooperative matrix kernels.
// Default tile: `BM = 64, BN = 64, BK = 32` (`LDK = 40`, `14.0 KiB` LDS) for SoA formats,
// and `BK = 64` (`LDK = 72`, `22.0 KiB` LDS) for raw `Q4_K` direct to halve scale decodes.
// Works identically for both SIMD16 (`8` planes -> 4 tiles/plane) and SIMD32 (`4` planes -> 8 tiles/plane).

#[cube]
fn cmma_xmx_load_x_64x32(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    k_blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    x_scale: f32,
) {
    // 128 threads Ã— 4 passes = 512 vec4 (64 rows Ã— 32 cols = 2048 elems).
    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    #[unroll]
    for pass in 0..4usize {
        let m = pass * 16usize + x_r0;
        let gb = b_base + m;
        let xv = if gb < batch_u {
            x[gb * vec4_cols + k_blk * 8usize + x_kv]
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * 40usize + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = f16::cast_from(xv.extract(c) * x_scale);
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn cmma_xmx_step_bk32(
    sh_x: &Shared<[f16]>,
    sh_w: &Shared<[f16]>,
    c0: &cmma::Matrix<f32>,
    c1: &cmma::Matrix<f32>,
    c2: &cmma::Matrix<f32>,
    c3: &cmma::Matrix<f32>,
    c4: &cmma::Matrix<f32>,
    c5: &cmma::Matrix<f32>,
    c6: &cmma::Matrix<f32>,
    c7: &cmma::Matrix<f32>,
    p: usize,
    n_planes: usize,
) {
    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a2 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a3 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let wm = p / 4usize;
    let wn = p % 4usize;
    let x_base = wm * 32usize * 40usize;
    let w_base = wn * 16usize * 40usize;
    let two_m = n_planes < 8usize;

    #[unroll]
    for k_sub in 0..2usize {
        let k_off = k_sub * 16usize;
        cmma::load(&mut b0, sh_w.slice(w_base + k_off, 2560usize), 40u32);
        cmma::load(&mut a0, sh_x.slice(x_base + k_off, 2560usize), 40u32);
        cmma::load(
            &mut a1,
            sh_x.slice(x_base + 8usize * 40usize + k_off, 2560usize),
            40u32,
        );
        cmma::load(
            &mut a2,
            sh_x.slice(x_base + 16usize * 40usize + k_off, 2560usize),
            40u32,
        );
        cmma::load(
            &mut a3,
            sh_x.slice(x_base + 24usize * 40usize + k_off, 2560usize),
            40u32,
        );
        cmma::execute(&a0, &b0, c0, c0);
        cmma::execute(&a1, &b0, c1, c1);
        cmma::execute(&a2, &b0, c2, c2);
        cmma::execute(&a3, &b0, c3, c3);
        if two_m {
            let x2 = 32usize * 40usize + k_off;
            cmma::load(&mut a0, sh_x.slice(x2, 2560usize), 40u32);
            cmma::load(&mut a1, sh_x.slice(x2 + 8usize * 40usize, 2560usize), 40u32);
            cmma::load(
                &mut a2,
                sh_x.slice(x2 + 16usize * 40usize, 2560usize),
                40u32,
            );
            cmma::load(
                &mut a3,
                sh_x.slice(x2 + 24usize * 40usize, 2560usize),
                40u32,
            );
            cmma::execute(&a0, &b0, c4, c4);
            cmma::execute(&a1, &b0, c5, c5);
            cmma::execute(&a2, &b0, c6, c6);
            cmma::execute(&a3, &b0, c7, c7);
        }
    }
}

#[cube]
fn cmma_xmx_load_x_64x64(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    k_blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    x_scale: f32,
) {
    // 128 threads x 8 passes = 1024 vec4 (64 rows x 64 cols = 4096 elems).
    let x_kv = tid % 16usize;
    let x_r0 = tid / 16usize;
    #[unroll]
    for pass in 0..8usize {
        let m = pass * 8usize + x_r0;
        let gb = b_base + m;
        let xv = if gb < batch_u {
            x[gb * vec4_cols + k_blk * 16usize + x_kv]
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * 72usize + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = f16::cast_from(xv.extract(c) * x_scale);
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn cmma_xmx_step_bk64(
    sh_x: &Shared<[f16]>,
    sh_w: &Shared<[f16]>,
    c0: &cmma::Matrix<f32>,
    c1: &cmma::Matrix<f32>,
    c2: &cmma::Matrix<f32>,
    c3: &cmma::Matrix<f32>,
    c4: &cmma::Matrix<f32>,
    c5: &cmma::Matrix<f32>,
    c6: &cmma::Matrix<f32>,
    c7: &cmma::Matrix<f32>,
    p: usize,
    n_planes: usize,
) {
    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a2 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a3 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let wm = p / 4usize;
    let wn = p % 4usize;
    let x_base = wm * 32usize * 72usize;
    let w_base = wn * 16usize * 72usize;
    let two_m = n_planes < 8usize;

    #[unroll]
    for k_sub in 0..4usize {
        let k_off = k_sub * 16usize;
        cmma::load(&mut b0, sh_w.slice(w_base + k_off, 4608usize), 72u32);
        cmma::load(&mut a0, sh_x.slice(x_base + k_off, 4608usize), 72u32);
        cmma::load(
            &mut a1,
            sh_x.slice(x_base + 8usize * 72usize + k_off, 4608usize),
            72u32,
        );
        cmma::load(
            &mut a2,
            sh_x.slice(x_base + 16usize * 72usize + k_off, 4608usize),
            72u32,
        );
        cmma::load(
            &mut a3,
            sh_x.slice(x_base + 24usize * 72usize + k_off, 4608usize),
            72u32,
        );
        cmma::execute(&a0, &b0, c0, c0);
        cmma::execute(&a1, &b0, c1, c1);
        cmma::execute(&a2, &b0, c2, c2);
        cmma::execute(&a3, &b0, c3, c3);
        if two_m {
            let x2 = 32usize * 72usize + k_off;
            cmma::load(&mut a0, sh_x.slice(x2, 4608usize), 72u32);
            cmma::load(&mut a1, sh_x.slice(x2 + 8usize * 72usize, 4608usize), 72u32);
            cmma::load(
                &mut a2,
                sh_x.slice(x2 + 16usize * 72usize, 4608usize),
                72u32,
            );
            cmma::load(
                &mut a3,
                sh_x.slice(x2 + 24usize * 72usize, 4608usize),
                72u32,
            );
            cmma::execute(&a0, &b0, c4, c4);
            cmma::execute(&a1, &b0, c5, c5);
            cmma::execute(&a2, &b0, c6, c6);
            cmma::execute(&a3, &b0, c7, c7);
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_xmx_tile(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    plane_dim: usize,
    m_tile: usize,
    n_tile: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
) {
    let sh_base = p * 128usize;
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 128usize),
        c,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let mut i = lane;
    while i < 128usize {
        let gm = m_tile + (i / 16usize);
        let gn = n_tile + (i % 16usize);
        if gm < batch_u && gn < rows_u {
            out[gm * rows_u + gn] = sh_out[sh_base + i] * inv_x_scale;
        }
        i += plane_dim;
    }
    sync_plane();
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_xmx_64x64_tiles(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c0: &cmma::Matrix<f32>,
    c1: &cmma::Matrix<f32>,
    c2: &cmma::Matrix<f32>,
    c3: &cmma::Matrix<f32>,
    c4: &cmma::Matrix<f32>,
    c5: &cmma::Matrix<f32>,
    c6: &cmma::Matrix<f32>,
    c7: &cmma::Matrix<f32>,
    p: usize,
    n_planes: usize,
    lane: usize,
    plane_dim: usize,
    b_base: usize,
    r_base: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
) {
    let wm = p / 4usize;
    let wn = p % 4usize;
    let m0 = b_base + wm * 32usize;
    let n0 = r_base + wn * 16usize;
    store_xmx_tile(
        sh_out,
        out,
        c0,
        p,
        lane,
        plane_dim,
        m0,
        n0,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_xmx_tile(
        sh_out,
        out,
        c1,
        p,
        lane,
        plane_dim,
        m0 + 8usize,
        n0,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_xmx_tile(
        sh_out,
        out,
        c2,
        p,
        lane,
        plane_dim,
        m0 + 16usize,
        n0,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_xmx_tile(
        sh_out,
        out,
        c3,
        p,
        lane,
        plane_dim,
        m0 + 24usize,
        n0,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    if n_planes < 8usize {
        let m1 = b_base + 32usize;
        store_xmx_tile(
            sh_out,
            out,
            c4,
            p,
            lane,
            plane_dim,
            m1,
            n0,
            batch_u,
            rows_u,
            inv_x_scale,
        );
        store_xmx_tile(
            sh_out,
            out,
            c5,
            p,
            lane,
            plane_dim,
            m1 + 8usize,
            n0,
            batch_u,
            rows_u,
            inv_x_scale,
        );
        store_xmx_tile(
            sh_out,
            out,
            c6,
            p,
            lane,
            plane_dim,
            m1 + 16usize,
            n0,
            batch_u,
            rows_u,
            inv_x_scale,
        );
        store_xmx_tile(
            sh_out,
            out,
            c7,
            p,
            lane,
            plane_dim,
            m1 + 24usize,
            n0,
            batch_u,
            rows_u,
            inv_x_scale,
        );
    }
}

#[cube]
fn zero_xmx_acc() -> cmma::Matrix<f32> {
    cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    )
}

/// Intel XMX `8x16x16` GEMM for raw GGML `Q4_K` (`144 B/sb`), `64x64x64` tile, `CubeDim = 128`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q4k_direct_xmx_64x64_bk64_kernel(
    raw_u32: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane_dim = PLANE_DIM as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 64usize;
    let row_stride_u32 = (cols_u / 256usize) * 36usize;

    let mut sh_x = Shared::<[f16]>::new_slice(64usize * 72usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 72usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();
    let c4 = zero_xmx_acc();
    let c5 = zero_xmx_acc();
    let c6 = zero_xmx_acc();
    let c7 = zero_xmx_acc();

    // 128 threads: 16 rows x 8 u32 words; each word yields 4 low + 4 high nibbles (64 cols/row).
    let w_r = tid / 8usize;
    let w_kc = tid % 8usize;

    for blk in 0..k_tiles {
        cmma_xmx_load_x_64x64(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        let sb = blk / 4usize;
        let chunk = blk % 4usize;
        let sb_off = sb * 36usize;
        let q_off = sb_off + 4usize + chunk * 8usize + w_kc;
        #[unroll]
        for pass in 0..4usize {
            let lr = pass * 16usize + w_r;
            let gr = r_base + lr;
            let valid = gr < rows_u;
            let rb = gr * row_stride_u32;
            let hdr0 = if valid { raw_u32[rb + sb_off] } else { 0u32 };
            let sw0 = if valid {
                raw_u32[rb + sb_off + 1usize]
            } else {
                0u32
            };
            let sw1 = if valid {
                raw_u32[rb + sb_off + 2usize]
            } else {
                0u32
            };
            let sw2 = if valid {
                raw_u32[rb + sb_off + 3usize]
            } else {
                0u32
            };
            let qw = if valid { raw_u32[rb + q_off] } else { 0u32 };
            let d = unpack_f16_lo(hdr0);
            let dmin = unpack_f16_hi(hdr0);
            let (sc0, m0, sc1, m1) = decode_q4k_direct_scales_gemm(sw0, sw1, sw2, chunk);
            let dd0 = d * f32::cast_from(sc0);
            let mm0 = dmin * f32::cast_from(m0);
            let dd1 = d * f32::cast_from(sc1);
            let mm1 = dmin * f32::cast_from(m1);
            let sh_row = lr * 72usize + w_kc * 4usize;
            #[unroll]
            for bi in 0..4usize {
                let byte_v = (qw >> ((bi * 8usize) as u32)) & 0xFFu32;
                sh_w[sh_row + bi] = f16::cast_from(f32::cast_from(byte_v & 0x0Fu32) * dd0 - mm0);
                sh_w[sh_row + 32usize + bi] =
                    f16::cast_from(f32::cast_from(byte_v >> 4u32) * dd1 - mm1);
            }
        }
        sync_cube();
        cmma_xmx_step_bk64(
            &sh_x, &sh_w, &c0, &c1, &c2, &c3, &c4, &c5, &c6, &c7, p, n_planes,
        );
        sync_cube();
    }

    store_xmx_64x64_tiles(
        &mut sh_out,
        out,
        &c0,
        &c1,
        &c2,
        &c3,
        &c4,
        &c5,
        &c6,
        &c7,
        p,
        n_planes,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// Intel XMX `8x16x16` GEMM for `Q6_K` SoA (`64x64x32`, `CubeDim = 128`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q6k_soa_xmx_64x64_bk32_kernel(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane_dim = PLANE_DIM as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let n_sub = (cols_u / 256usize) * 16usize;
    let k_tiles = cols_u / 32usize;
    let ql_stride = n_sub * 2usize;

    let mut sh_x = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();
    let c4 = zero_xmx_acc();
    let c5 = zero_xmx_acc();
    let c6 = zero_xmx_acc();
    let c7 = zero_xmx_acc();

    // 128 threads: 32 rows Ã— 4 chunks of 8 elems; 2 passes = 64 rows.
    let w_r0 = tid / 4usize;
    let w_kc = tid % 4usize;
    let sub_off = w_kc / 2usize;
    let wi = w_kc % 2usize;
    let qh_shift_base = (wi * 16usize) as u32;

    for blk in 0..k_tiles {
        cmma_xmx_load_x_64x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        let s_idx = blk * 2usize + s_off_val(sub_off);
        #[unroll]
        for pass in 0..2usize {
            let lr = pass * 32usize + w_r0;
            let gr = r_base + lr;
            let valid = gr < rows_u;
            let sc_w = if valid {
                scales[gr * k_tiles + blk]
            } else {
                0u32
            };
            let d = if sub_off == 0usize {
                unpack_f16_lo(sc_w)
            } else {
                unpack_f16_hi(sc_w)
            };
            let qh_w = if valid { qh[gr * n_sub + s_idx] } else { 0u32 };
            let ql_w = if valid {
                ql[gr * ql_stride + s_idx * 2usize + wi]
            } else {
                0u32
            };
            let sh_off = lr * 40usize + w_kc * 8usize;
            #[unroll]
            for w_i in 0..8usize {
                let l_sh = (w_i * 4usize) as u32;
                let h_sh = qh_shift_base + (w_i * 2usize) as u32;
                let q = ((ql_w >> l_sh) & 0x0Fu32) | (((qh_w >> h_sh) & 0x03u32) << 4u32);
                sh_w[sh_off + w_i] = f16::cast_from((f32::cast_from(q) - 32.0f32) * d);
            }
        }
        sync_cube();
        cmma_xmx_step_bk32(
            &sh_x, &sh_w, &c0, &c1, &c2, &c3, &c4, &c5, &c6, &c7, p, n_planes,
        );
        sync_cube();
    }

    store_xmx_64x64_tiles(
        &mut sh_out,
        out,
        &c0,
        &c1,
        &c2,
        &c3,
        &c4,
        &c5,
        &c6,
        &c7,
        p,
        n_planes,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
        1.0f32,
    );
}

#[cube]
fn s_off_val(s: usize) -> usize {
    s
}

/// Intel XMX `8x16x16` GEMM for `Q8_0` SoA (`64x64x32`, `CubeDim = 128`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q8_0_soa_xmx_64x64_bk32_kernel(
    qs: &[u32],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane_dim = PLANE_DIM as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let qs_stride = qs_row_stride_u32 as usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 32usize;

    let mut sh_x = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();
    let c4 = zero_xmx_acc();
    let c5 = zero_xmx_acc();
    let c6 = zero_xmx_acc();
    let c7 = zero_xmx_acc();

    // 128 threads: 16 rows Ã— 8 u32 words (4 passes = 64 rows).
    let w_r0 = tid / 8usize;
    let w_kc = tid % 8usize;
    for blk in 0..k_tiles {
        cmma_xmx_load_x_64x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, x_scale);
        #[unroll]
        for pass in 0..4usize {
            let lr = pass * 16usize + w_r0;
            let gr = r_base + lr;
            let valid = gr < rows_u;
            let d = if valid {
                f32::cast_from(scales[gr * spr_f16 + blk])
            } else {
                0.0f32
            };
            let qw = if valid {
                qs[gr * qs_stride + blk * 8usize + w_kc]
            } else {
                0u32
            };
            let sh_off = lr * 40usize + w_kc * 4usize;
            #[unroll]
            for bi in 0..4usize {
                sh_w[sh_off + bi] =
                    f16::cast_from(sign_extend_i8(qw >> ((bi * 8usize) as u32)) * d);
            }
        }
        sync_cube();
        cmma_xmx_step_bk32(
            &sh_x, &sh_w, &c0, &c1, &c2, &c3, &c4, &c5, &c6, &c7, p, n_planes,
        );
        sync_cube();
    }

    store_xmx_64x64_tiles(
        &mut sh_out,
        out,
        &c0,
        &c1,
        &c2,
        &c3,
        &c4,
        &c5,
        &c6,
        &c7,
        p,
        n_planes,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
        inv_x_scale,
    );
}

#[inline]
fn can_use_xmx(dev: &UmaDevice) -> bool {
    !dev.supports_cmma_f16_f32
        && dev.supports_cmma_xmx_f16_f32
        && dev.profile.max_shared_mem_bytes >= 16 * 1024
        && dev.plane_size_min >= 16
}

pub(super) fn try_gemm_q4k_direct_xmx(
    dev: &UmaDevice,
    raw_u32: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_xmx(dev)
        || dev.profile.max_shared_mem_bytes < 24 * 1024
        || batch < 9
        || !cols.is_multiple_of(256)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
    unsafe {
        gemm_q4k_direct_xmx_64x64_bk64_kernel::launch_unchecked(
            &dev.client,
            count,
            CubeDim::new_1d(128),
            raw_u32.as_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
    true
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_gemm_q6k_soa_xmx(
    dev: &UmaDevice,
    ql: &GpuBuffer,
    qh: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_xmx(dev) || batch < 9 || !cols.is_multiple_of(256) || !x.len.is_multiple_of(4) {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
    unsafe {
        gemm_q6k_soa_xmx_64x64_bk32_kernel::launch_unchecked(
            &dev.client,
            count,
            CubeDim::new_1d(128),
            ql.as_arg(),
            qh.as_arg(),
            scales.as_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
    true
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_gemm_q8_0_soa_xmx(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) -> bool {
    if !can_use_xmx(dev) || batch < 9 || !cols.is_multiple_of(32) || !x.len.is_multiple_of(4) {
        return false;
    }
    let (x_scale, inv_x_scale) = if cols > 16384 {
        (1.0f32 / 32.0f32, 32.0f32)
    } else {
        (1.0f32, 1.0f32)
    };
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
    unsafe {
        gemm_q8_0_soa_xmx_64x64_bk32_kernel::launch_unchecked(
            &dev.client,
            count,
            CubeDim::new_1d(128),
            qs.as_arg(),
            scales.as_f16_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            x_scale,
            inv_x_scale,
        );
    }
    dev.record_launch();
    true
}

/// Intel XMX `8x16x16` GEMM for `Q4_K` SoA (`64x64x32`, `CubeDim = 128`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q4k_soa_xmx_64x64_bk32_kernel(
    qs: &[u32],
    scales_mins: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane_dim = PLANE_DIM as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let qs_stride = (cols_u / 256usize) * 32usize;
    let spr_f16 = (cols_u / 256usize) * 16usize;

    let mut sh_x = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();
    let c4 = zero_xmx_acc();
    let c5 = zero_xmx_acc();
    let c6 = zero_xmx_acc();
    let c7 = zero_xmx_acc();

    // 128 threads: 16 rows Ã— 8 u32 words (4 passes = 64 rows Ã— 32 cols).
    let w_r0 = tid / 8usize;
    let w_kc = tid % 8usize;
    for blk in 0..k_tiles {
        cmma_xmx_load_x_64x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        let sb = blk / 8usize;
        let in_sb = blk % 8usize;
        let chunk = in_sb / 2usize;
        let is_hi_nib = (in_sb & 1usize) != 0usize;
        let sm_off = sb * 16usize + chunk * 4usize + select(is_hi_nib, 2usize, 0usize);
        let q_off = sb * 32usize + chunk * 8usize + w_kc;
        #[unroll]
        for pass in 0..4usize {
            let lr = pass * 16usize + w_r0;
            let gr = r_base + lr;
            let valid = gr < rows_u;
            let d = if valid {
                f32::cast_from(scales_mins[gr * spr_f16 + sm_off])
            } else {
                0.0f32
            };
            let m = if valid {
                f32::cast_from(scales_mins[gr * spr_f16 + sm_off + 1usize])
            } else {
                0.0f32
            };
            let qw = if valid {
                qs[gr * qs_stride + q_off]
            } else {
                0u32
            };
            let sh_row = lr * 40usize + w_kc * 4usize;
            #[unroll]
            for bi in 0..4usize {
                let byte_v = (qw >> ((bi * 8usize) as u32)) & 0xFFu32;
                let nib = select(is_hi_nib, byte_v >> 4u32, byte_v & 0x0Fu32);
                sh_w[sh_row + bi] = f16::cast_from(f32::cast_from(nib) * d - m);
            }
        }
        sync_cube();
        cmma_xmx_step_bk32(
            &sh_x, &sh_w, &c0, &c1, &c2, &c3, &c4, &c5, &c6, &c7, p, n_planes,
        );
        sync_cube();
    }

    store_xmx_64x64_tiles(
        &mut sh_out,
        out,
        &c0,
        &c1,
        &c2,
        &c3,
        &c4,
        &c5,
        &c6,
        &c7,
        p,
        n_planes,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// Intel XMX `8x16x16` GEMM for `Q5_K` SoA (`64x64x32`, `CubeDim = 128`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q5k_soa_xmx_64x64_bk32_kernel(
    qs: &[Vector<u32, Const<4>>],
    qh: &[u32],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane_dim = PLANE_DIM as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let n_sub = cols_u / 32usize;
    let k_tiles = cols_u / 32usize;

    let mut sh_x = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_w = Shared::<[f16]>::new_slice(64usize * 40usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();
    let c4 = zero_xmx_acc();
    let c5 = zero_xmx_acc();
    let c6 = zero_xmx_acc();
    let c7 = zero_xmx_acc();

    // 128 threads: 64 rows Ã— 2 halves (each half unpacks 16 weights = 2 u32 words in 1 pass).
    let w_r0 = tid / 2usize;
    let w_half = tid % 2usize;
    let gr = r_base + w_r0;
    let valid = gr < rows_u;
    let row_sub_base = gr * n_sub;
    let sh_w_base = w_r0 * 40usize + w_half * 16usize;
    let hb_base = (w_half * 16usize) as u32;

    for blk in 0..k_tiles {
        cmma_xmx_load_x_64x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        if valid {
            let idx = row_sub_base + blk;
            let sm = scales_mins[idx];
            let qh_w = qh[idx];
            let qs_v = qs[idx];
            let d = unpack_f16_lo(sm);
            let m = unpack_f16_hi(sm);
            let qw0 = if w_half == 0usize {
                qs_v.extract(0usize)
            } else {
                qs_v.extract(2usize)
            };
            let qw1 = if w_half == 0usize {
                qs_v.extract(1usize)
            } else {
                qs_v.extract(3usize)
            };
            #[unroll]
            for ni in 0..8usize {
                let sh4 = (ni * 4usize) as u32;
                let hb0 = hb_base + ni as u32;
                let qv0 = ((qw0 >> sh4) & 0x0Fu32) | (((qh_w >> hb0) & 1u32) << 4u32);
                sh_w[sh_w_base + ni] = f16::cast_from(d * f32::cast_from(qv0) - m);
                let hb1 = hb_base + (8usize + ni) as u32;
                let qv1 = ((qw1 >> sh4) & 0x0Fu32) | (((qh_w >> hb1) & 1u32) << 4u32);
                sh_w[sh_w_base + 8usize + ni] = f16::cast_from(d * f32::cast_from(qv1) - m);
            }
        } else {
            let z = f16::new(0.0f32);
            #[unroll]
            for i in 0..16usize {
                sh_w[sh_w_base + i] = z;
            }
        }
        sync_cube();
        cmma_xmx_step_bk32(
            &sh_x, &sh_w, &c0, &c1, &c2, &c3, &c4, &c5, &c6, &c7, p, n_planes,
        );
        sync_cube();
    }

    store_xmx_64x64_tiles(
        &mut sh_out,
        out,
        &c0,
        &c1,
        &c2,
        &c3,
        &c4,
        &c5,
        &c6,
        &c7,
        p,
        n_planes,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
        1.0f32,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_gemm_q4k_soa_xmx(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_xmx(dev) || batch < 9 || !cols.is_multiple_of(256) || !x.len.is_multiple_of(4) {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
    unsafe {
        gemm_q4k_soa_xmx_64x64_bk32_kernel::launch_unchecked(
            &dev.client,
            count,
            CubeDim::new_1d(128),
            qs.as_arg(),
            scales_mins.as_f16_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
    true
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_gemm_q5k_soa_xmx(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    qh: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_xmx(dev)
        || batch < 9
        || !cols.is_multiple_of(256)
        || !qs.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
    unsafe {
        gemm_q5k_soa_xmx_64x64_bk32_kernel::launch_unchecked(
            &dev.client,
            count,
            CubeDim::new_1d(128),
            qs.as_vec4_arg(),
            qh.as_arg(),
            scales_mins.as_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
    true
}
