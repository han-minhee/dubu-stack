use super::kquants::decode_q4k_direct_scales_gemm;
use super::swizzle_tile_packed;
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo, unpack_f16_pair};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use half::f16;

// Intel XMX `8x16x16` (`f16 x f16 -> f32`) cooperative matrix kernels.
// Default tile: `BM = 64, BN = 64, BK = 32` (`LDK = 40` pad=8 avoids 16-bank conflicts on 32-bank
// Xe SLM, `14.0 KiB` SLM) for SoA/iGPU formats, and `BK = 64` (`LDK = 64` pad=0, `20.0 KiB` SLM,
// `256t`) scaled by SLM/L2 tier. Supports both SIMD16 and SIMD32 via comptime specialization.

const LDK32: usize = 40;
const LDK32_U32: u32 = 40;
const SH32_LEN: usize = 64 * LDK32;

const LDK64: usize = 72;
const LDK64_U32: u32 = 72;
const SH64_LEN: usize = 64 * LDK64;

#[cube]
pub(crate) fn cmma_xmx_load_x_64x32(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    k_blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    x_scale: f32,
) {
    // 128 threads x 4 passes = 512 vec4 (64 rows x 32 cols = 2048 elems).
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
        let sh_off = m * LDK32 + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = f16::cast_from(xv.extract(c) * x_scale);
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cmma_xmx_step_bk32(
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
    let x_base = wm * 32usize * LDK32;
    let w_base = wn * 16usize * LDK32;
    let two_m = n_planes < 8usize;

    #[unroll]
    for k_sub in 0..2usize {
        let k_off = k_sub * 16usize;
        cmma::load(&mut b0, sh_w.slice(w_base + k_off, SH32_LEN), LDK32_U32);
        cmma::load(&mut a0, sh_x.slice(x_base + k_off, SH32_LEN), LDK32_U32);
        cmma::load(
            &mut a1,
            sh_x.slice(x_base + 8usize * LDK32 + k_off, SH32_LEN),
            LDK32_U32,
        );
        cmma::load(
            &mut a2,
            sh_x.slice(x_base + 16usize * LDK32 + k_off, SH32_LEN),
            LDK32_U32,
        );
        cmma::load(
            &mut a3,
            sh_x.slice(x_base + 24usize * LDK32 + k_off, SH32_LEN),
            LDK32_U32,
        );
        cmma::execute(&a0, &b0, c0, c0);
        cmma::execute(&a1, &b0, c1, c1);
        cmma::execute(&a2, &b0, c2, c2);
        cmma::execute(&a3, &b0, c3, c3);
        if two_m {
            let x2 = 32usize * LDK32 + k_off;
            cmma::load(&mut a0, sh_x.slice(x2, SH32_LEN), LDK32_U32);
            cmma::load(
                &mut a1,
                sh_x.slice(x2 + 8usize * LDK32, SH32_LEN),
                LDK32_U32,
            );
            cmma::load(
                &mut a2,
                sh_x.slice(x2 + 16usize * LDK32, SH32_LEN),
                LDK32_U32,
            );
            cmma::load(
                &mut a3,
                sh_x.slice(x2 + 24usize * LDK32, SH32_LEN),
                LDK32_U32,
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
        let sh_off = m * LDK64 + x_kv * 4usize;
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
    let x_base = wm * 32usize * LDK64;
    let w_base = wn * 16usize * LDK64;
    let two_m = n_planes < 8usize;

    #[unroll]
    for k_sub in 0..4usize {
        let k_off = k_sub * 16usize;
        cmma::load(&mut b0, sh_w.slice(w_base + k_off, SH64_LEN), LDK64_U32);
        cmma::load(&mut a0, sh_x.slice(x_base + k_off, SH64_LEN), LDK64_U32);
        cmma::load(
            &mut a1,
            sh_x.slice(x_base + 8usize * LDK64 + k_off, SH64_LEN),
            LDK64_U32,
        );
        cmma::load(
            &mut a2,
            sh_x.slice(x_base + 16usize * LDK64 + k_off, SH64_LEN),
            LDK64_U32,
        );
        cmma::load(
            &mut a3,
            sh_x.slice(x_base + 24usize * LDK64 + k_off, SH64_LEN),
            LDK64_U32,
        );
        cmma::execute(&a0, &b0, c0, c0);
        cmma::execute(&a1, &b0, c1, c1);
        cmma::execute(&a2, &b0, c2, c2);
        cmma::execute(&a3, &b0, c3, c3);
        if two_m {
            let x2 = 32usize * LDK64 + k_off;
            cmma::load(&mut a0, sh_x.slice(x2, SH64_LEN), LDK64_U32);
            cmma::load(
                &mut a1,
                sh_x.slice(x2 + 8usize * LDK64, SH64_LEN),
                LDK64_U32,
            );
            cmma::load(
                &mut a2,
                sh_x.slice(x2 + 16usize * LDK64, SH64_LEN),
                LDK64_U32,
            );
            cmma::load(
                &mut a3,
                sh_x.slice(x2 + 24usize * LDK64, SH64_LEN),
                LDK64_U32,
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
fn store_xmx_tile_swiglu(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    g_mat: &cmma::Matrix<f32>,
    u_mat: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    plane_dim: usize,
    m_tile: usize,
    n_tile: usize,
    batch_u: usize,
    rows_u: usize,
) {
    let sh_base = p * 128usize;
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 128usize),
        g_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let mut g_regs = Array::<f32>::new(8usize);
    let mut i = lane;
    let mut k = 0usize;
    while i < 128usize {
        g_regs[k] = sh_out[sh_base + i];
        i += plane_dim;
        k += 1usize;
    }
    sync_plane();
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 128usize),
        u_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    i = lane;
    k = 0usize;
    while i < 128usize {
        let gm = m_tile + (i / 16usize);
        let gn = n_tile + (i % 16usize);
        if gm < batch_u && gn < rows_u {
            let g = g_regs[k];
            let u = sh_out[sh_base + i];
            let sig = 1.0f32 / (1.0f32 + f32::exp(-g));
            out[gm * rows_u + gn] = g * sig * u;
        }
        i += plane_dim;
        k += 1usize;
    }
    sync_plane();
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn store_xmx_64x64_tiles(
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
#[allow(clippy::too_many_arguments)]
fn store_xmx_64x64_swiglu_tiles(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    g0: &cmma::Matrix<f32>,
    g1: &cmma::Matrix<f32>,
    g2: &cmma::Matrix<f32>,
    g3: &cmma::Matrix<f32>,
    g4: &cmma::Matrix<f32>,
    g5: &cmma::Matrix<f32>,
    g6: &cmma::Matrix<f32>,
    g7: &cmma::Matrix<f32>,
    u0: &cmma::Matrix<f32>,
    u1: &cmma::Matrix<f32>,
    u2: &cmma::Matrix<f32>,
    u3: &cmma::Matrix<f32>,
    u4: &cmma::Matrix<f32>,
    u5: &cmma::Matrix<f32>,
    u6: &cmma::Matrix<f32>,
    u7: &cmma::Matrix<f32>,
    p: usize,
    n_planes: usize,
    lane: usize,
    plane_dim: usize,
    b_base: usize,
    r_base: usize,
    batch_u: usize,
    rows_u: usize,
) {
    let wm = p / 4usize;
    let wn = p % 4usize;
    let m0 = b_base + wm * 32usize;
    let n0 = r_base + wn * 16usize;
    store_xmx_tile_swiglu(
        sh_out, out, g0, u0, p, lane, plane_dim, m0, n0, batch_u, rows_u,
    );
    store_xmx_tile_swiglu(
        sh_out,
        out,
        g1,
        u1,
        p,
        lane,
        plane_dim,
        m0 + 8usize,
        n0,
        batch_u,
        rows_u,
    );
    store_xmx_tile_swiglu(
        sh_out,
        out,
        g2,
        u2,
        p,
        lane,
        plane_dim,
        m0 + 16usize,
        n0,
        batch_u,
        rows_u,
    );
    store_xmx_tile_swiglu(
        sh_out,
        out,
        g3,
        u3,
        p,
        lane,
        plane_dim,
        m0 + 24usize,
        n0,
        batch_u,
        rows_u,
    );
    if n_planes < 8usize {
        let m1 = b_base + 32usize;
        store_xmx_tile_swiglu(
            sh_out, out, g4, u4, p, lane, plane_dim, m1, n0, batch_u, rows_u,
        );
        store_xmx_tile_swiglu(
            sh_out,
            out,
            g5,
            u5,
            p,
            lane,
            plane_dim,
            m1 + 8usize,
            n0,
            batch_u,
            rows_u,
        );
        store_xmx_tile_swiglu(
            sh_out,
            out,
            g6,
            u6,
            p,
            lane,
            plane_dim,
            m1 + 16usize,
            n0,
            batch_u,
            rows_u,
        );
        store_xmx_tile_swiglu(
            sh_out,
            out,
            g7,
            u7,
            p,
            lane,
            plane_dim,
            m1 + 24usize,
            n0,
            batch_u,
            rows_u,
        );
    }
}

#[cube]
pub(crate) fn zero_xmx_acc() -> cmma::Matrix<f32> {
    cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    )
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn load_q4k_direct_tile_64x64(
    raw_v4: &[Vector<u32, Const<4>>],
    sh_w: &mut Shared<[f16]>,
    w_r: usize,
    half: usize,
    r_base: usize,
    rows_u: usize,
    row_stride_v4: usize,
    blk: usize,
) {
    let gr = r_base + w_r;
    let valid = gr < rows_u;
    let sb = blk / 4usize;
    let chunk = blk % 4usize;
    let rb = gr * row_stride_v4;
    let sb_off = sb * 9usize;
    let q_off = sb_off + 1usize + chunk * 2usize + half;
    let hdr = if valid {
        raw_v4[rb + sb_off]
    } else {
        Vector::new(0u32)
    };
    let qv = if valid {
        raw_v4[rb + q_off]
    } else {
        Vector::new(0u32)
    };
    let dm = unpack_f16_pair(hdr.extract(0usize));
    let d = dm.extract(0usize);
    let dmin = dm.extract(1usize);
    let (sc0, m0, sc1, m1) = decode_q4k_direct_scales_gemm(
        hdr.extract(1usize),
        hdr.extract(2usize),
        hdr.extract(3usize),
        chunk,
    );
    let dd0 = d * f32::cast_from(sc0);
    let mm0 = dmin * f32::cast_from(m0);
    let dd1 = d * f32::cast_from(sc1);
    let mm1 = dmin * f32::cast_from(m1);
    let row_base = w_r * LDK64 + half * 16usize;
    #[unroll]
    for wi in 0..4usize {
        let qw = qv.extract(wi);
        let b0 = qw & 0xFFu32;
        let b1 = (qw >> 8u32) & 0xFFu32;
        let b2 = (qw >> 16u32) & 0xFFu32;
        let b3 = (qw >> 24u32) & 0xFFu32;
        let off = row_base + wi * 4usize;
        sh_w[off] = f16::cast_from(f32::cast_from(b0 & 0x0Fu32) * dd0 - mm0);
        sh_w[off + 1usize] = f16::cast_from(f32::cast_from(b1 & 0x0Fu32) * dd0 - mm0);
        sh_w[off + 2usize] = f16::cast_from(f32::cast_from(b2 & 0x0Fu32) * dd0 - mm0);
        sh_w[off + 3usize] = f16::cast_from(f32::cast_from(b3 & 0x0Fu32) * dd0 - mm0);
        let off_hi = off + 32usize;
        sh_w[off_hi] = f16::cast_from(f32::cast_from(b0 >> 4u32) * dd1 - mm1);
        sh_w[off_hi + 1usize] = f16::cast_from(f32::cast_from(b1 >> 4u32) * dd1 - mm1);
        sh_w[off_hi + 2usize] = f16::cast_from(f32::cast_from(b2 >> 4u32) * dd1 - mm1);
        sh_w[off_hi + 3usize] = f16::cast_from(f32::cast_from(b3 >> 4u32) * dd1 - mm1);
    }
}

/// Intel XMX `8x16x16` GEMM for raw GGML `Q4_K` (`144 B = 9 x vec4<u32>`), `64x64x64` tile, `CubeDim = 128`.
/// Single pass over all 64 rows (`64 rows x 2 halves`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q4k_direct_xmx_64x64_bk64_kernel(
    raw_v4: &[Vector<u32, Const<4>>],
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
    let row_stride_v4 = (cols_u / 256usize) * 9usize;

    let mut sh_x = Shared::<[f16]>::new_slice(SH64_LEN);
    let mut sh_w = Shared::<[f16]>::new_slice(SH64_LEN);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();
    let c4 = zero_xmx_acc();
    let c5 = zero_xmx_acc();
    let c6 = zero_xmx_acc();
    let c7 = zero_xmx_acc();

    let w_r = tid / 2usize;
    let half = tid % 2usize;

    for blk in 0..k_tiles {
        cmma_xmx_load_x_64x64(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        load_q4k_direct_tile_64x64(
            raw_v4,
            &mut sh_w,
            w_r,
            half,
            r_base,
            rows_u,
            row_stride_v4,
            blk,
        );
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

/// Fused Intel XMX `8x16x16` Gate + Up + SwiGLU for raw GGML `Q4_K` (`64x64x64`, `22 KiB` SLM).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q4k_direct_gate_up_swiglu_xmx_64x64_bk64_kernel(
    g_raw: &[Vector<u32, Const<4>>],
    u_raw: &[Vector<u32, Const<4>>],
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
    let row_stride_v4 = (cols_u / 256usize) * 9usize;

    let mut sh_x = Shared::<[f16]>::new_slice(SH64_LEN);
    let mut sh_w = Shared::<[f16]>::new_slice(SH64_LEN);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let g0 = zero_xmx_acc();
    let g1 = zero_xmx_acc();
    let g2 = zero_xmx_acc();
    let g3 = zero_xmx_acc();
    let g4 = zero_xmx_acc();
    let g5 = zero_xmx_acc();
    let g6 = zero_xmx_acc();
    let g7 = zero_xmx_acc();
    let u0 = zero_xmx_acc();
    let u1 = zero_xmx_acc();
    let u2 = zero_xmx_acc();
    let u3 = zero_xmx_acc();
    let u4 = zero_xmx_acc();
    let u5 = zero_xmx_acc();
    let u6 = zero_xmx_acc();
    let u7 = zero_xmx_acc();

    let w_r = tid / 2usize;
    let half = tid % 2usize;

    for blk in 0..k_tiles {
        cmma_xmx_load_x_64x64(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        load_q4k_direct_tile_64x64(
            g_raw,
            &mut sh_w,
            w_r,
            half,
            r_base,
            rows_u,
            row_stride_v4,
            blk,
        );
        sync_cube();
        cmma_xmx_step_bk64(
            &sh_x, &sh_w, &g0, &g1, &g2, &g3, &g4, &g5, &g6, &g7, p, n_planes,
        );
        sync_cube();
        load_q4k_direct_tile_64x64(
            u_raw,
            &mut sh_w,
            w_r,
            half,
            r_base,
            rows_u,
            row_stride_v4,
            blk,
        );
        sync_cube();
        cmma_xmx_step_bk64(
            &sh_x, &sh_w, &u0, &u1, &u2, &u3, &u4, &u5, &u6, &u7, p, n_planes,
        );
        sync_cube();
    }

    store_xmx_64x64_swiglu_tiles(
        &mut sh_out,
        out,
        &g0,
        &g1,
        &g2,
        &g3,
        &g4,
        &g5,
        &g6,
        &g7,
        &u0,
        &u1,
        &u2,
        &u3,
        &u4,
        &u5,
        &u6,
        &u7,
        p,
        n_planes,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
    );
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn load_q6k_soa_tile_64x32(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
    sh_w: &mut Shared<[f16]>,
    w_r0: usize,
    w_kc: usize,
    sub_off: usize,
    wi: usize,
    qh_shift_base: u32,
    r_base: usize,
    rows_u: usize,
    n_sub: usize,
    ql_stride: usize,
    k_tiles: usize,
    blk: usize,
) {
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
        let sh_off = lr * LDK32 + w_kc * 8usize;
        #[unroll]
        for w_i in 0..8usize {
            let l_sh = (w_i * 4usize) as u32;
            let h_sh = qh_shift_base + (w_i * 2usize) as u32;
            let q = ((ql_w >> l_sh) & 0x0Fu32) | (((qh_w >> h_sh) & 0x03u32) << 4u32);
            sh_w[sh_off + w_i] = f16::cast_from((f32::cast_from(q) - 32.0f32) * d);
        }
    }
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

    let mut sh_x = Shared::<[f16]>::new_slice(SH32_LEN);
    let mut sh_w = Shared::<[f16]>::new_slice(SH32_LEN);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();
    let c4 = zero_xmx_acc();
    let c5 = zero_xmx_acc();
    let c6 = zero_xmx_acc();
    let c7 = zero_xmx_acc();

    let w_r0 = tid / 4usize;
    let w_kc = tid % 4usize;
    let sub_off = w_kc / 2usize;
    let wi = w_kc % 2usize;
    let qh_shift_base = (wi * 16usize) as u32;

    for blk in 0..k_tiles {
        cmma_xmx_load_x_64x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        load_q6k_soa_tile_64x32(
            ql,
            qh,
            scales,
            &mut sh_w,
            w_r0,
            w_kc,
            sub_off,
            wi,
            qh_shift_base,
            r_base,
            rows_u,
            n_sub,
            ql_stride,
            k_tiles,
            blk,
        );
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

/// Fused Intel XMX `8x16x16` Gate + Up + SwiGLU for `Q6_K` SoA (`64x64x32`, `14 KiB` SLM).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q6k_gate_up_swiglu_xmx_64x64_bk32_kernel(
    g_ql: &[u32],
    g_qh: &[u32],
    g_scales: &[u32],
    u_ql: &[u32],
    u_qh: &[u32],
    u_scales: &[u32],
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

    let mut sh_x = Shared::<[f16]>::new_slice(SH32_LEN);
    let mut sh_w = Shared::<[f16]>::new_slice(SH32_LEN);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let g0 = zero_xmx_acc();
    let g1 = zero_xmx_acc();
    let g2 = zero_xmx_acc();
    let g3 = zero_xmx_acc();
    let g4 = zero_xmx_acc();
    let g5 = zero_xmx_acc();
    let g6 = zero_xmx_acc();
    let g7 = zero_xmx_acc();
    let u0 = zero_xmx_acc();
    let u1 = zero_xmx_acc();
    let u2 = zero_xmx_acc();
    let u3 = zero_xmx_acc();
    let u4 = zero_xmx_acc();
    let u5 = zero_xmx_acc();
    let u6 = zero_xmx_acc();
    let u7 = zero_xmx_acc();

    let w_r0 = tid / 4usize;
    let w_kc = tid % 4usize;
    let sub_off = w_kc / 2usize;
    let wi = w_kc % 2usize;
    let qh_shift_base = (wi * 16usize) as u32;

    for blk in 0..k_tiles {
        cmma_xmx_load_x_64x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        load_q6k_soa_tile_64x32(
            g_ql,
            g_qh,
            g_scales,
            &mut sh_w,
            w_r0,
            w_kc,
            sub_off,
            wi,
            qh_shift_base,
            r_base,
            rows_u,
            n_sub,
            ql_stride,
            k_tiles,
            blk,
        );
        sync_cube();
        cmma_xmx_step_bk32(
            &sh_x, &sh_w, &g0, &g1, &g2, &g3, &g4, &g5, &g6, &g7, p, n_planes,
        );
        sync_cube();
        load_q6k_soa_tile_64x32(
            u_ql,
            u_qh,
            u_scales,
            &mut sh_w,
            w_r0,
            w_kc,
            sub_off,
            wi,
            qh_shift_base,
            r_base,
            rows_u,
            n_sub,
            ql_stride,
            k_tiles,
            blk,
        );
        sync_cube();
        cmma_xmx_step_bk32(
            &sh_x, &sh_w, &u0, &u1, &u2, &u3, &u4, &u5, &u6, &u7, p, n_planes,
        );
        sync_cube();
    }

    store_xmx_64x64_swiglu_tiles(
        &mut sh_out,
        out,
        &g0,
        &g1,
        &g2,
        &g3,
        &g4,
        &g5,
        &g6,
        &g7,
        &u0,
        &u1,
        &u2,
        &u3,
        &u4,
        &u5,
        &u6,
        &u7,
        p,
        n_planes,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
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

    let mut sh_x = Shared::<[f16]>::new_slice(SH32_LEN);
    let mut sh_w = Shared::<[f16]>::new_slice(SH32_LEN);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();
    let c4 = zero_xmx_acc();
    let c5 = zero_xmx_acc();
    let c6 = zero_xmx_acc();
    let c7 = zero_xmx_acc();

    // 128 threads: 16 rows x 8 u32 words (4 passes = 64 rows).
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
            let sh_off = lr * LDK32 + w_kc * 4usize;
            sh_w[sh_off] = f16::cast_from(sign_extend_i8(qw) * d);
            sh_w[sh_off + 1usize] = f16::cast_from(sign_extend_i8(qw >> 8u32) * d);
            sh_w[sh_off + 2usize] = f16::cast_from(sign_extend_i8(qw >> 16u32) * d);
            sh_w[sh_off + 3usize] = f16::cast_from(sign_extend_i8(qw >> 24u32) * d);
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
pub(crate) fn can_use_xmx(dev: &Device) -> bool {
    !dev.supports_cmma_f16_f32
        && dev.supports_cmma_xmx_f16_f32
        && dev.profile.max_shared_mem_bytes >= 16 * 1024
        && dev.plane_size_min >= 16
}

#[inline]
pub(crate) fn can_use_xmx_256t_pad0(dev: &Device) -> bool {
    dev.profile.family == crate::core::TargetFamily::IntelGpu
        && (dev.profile.plane_dim == 16 || dev.profile.plane_dim == 32)
        && dev.profile.max_shared_mem_bytes >= 32 * 1024
}

/// Whether discrete Intel Arc (`B580`/`B570` Xe2, `A770` Alchemist, future `Xe4` discrete with
/// `>= 64 KiB` SLM and large L2/VRAM BW) should promote Row-Quad / `U_PROG24` XMX GEMM to
/// `BK=64, CubeDim=256` (`20 KiB` SLM), while Core Ultra iGPUs keep `BK=32, CubeDim=128` (`12 KiB` SLM).
#[inline]
pub(crate) fn can_use_xmx_rq_bk64_256t(dev: &Device, cols: usize) -> bool {
    dev.profile.family == crate::core::TargetFamily::IntelGpu
        && cols.is_multiple_of(64)
        && (dev.profile.plane_dim == 16 || dev.profile.plane_dim == 32)
        && ((!dev.profile.unified_memory && dev.profile.max_shared_mem_bytes >= 64 * 1024)
            || std::env::var_os("DUBU_INTEL_RQ_XMX_BK64").is_some())
        && std::env::var_os("DUBU_INTEL_RQ_XMX_BK32").is_none()
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn cmma_xmx_load_x_64x64_pad0(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    k_blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    x_scale: f32,
    #[comptime] n_threads: usize,
) {
    let x_kv = tid % 16usize;
    let x_r0 = tid / 16usize;
    let row_step = comptime!(n_threads / 16usize);
    let n_passes = comptime!(64usize / row_step);
    #[unroll]
    for pass in 0..n_passes {
        let m = pass * row_step + x_r0;
        let gb = b_base + m;
        let xv = if gb < batch_u {
            x[gb * vec4_cols + k_blk * 16usize + x_kv]
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * 64usize + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = f16::cast_from(xv.extract(c) * x_scale);
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn cmma_xmx_step_bk64_256t_2x2(
    sh_x: &Shared<[f16]>,
    sh_w: &Shared<[f16]>,
    c0: &cmma::Matrix<f32>,
    c1: &cmma::Matrix<f32>,
    c2: &cmma::Matrix<f32>,
    c3: &cmma::Matrix<f32>,
    p: usize,
    #[comptime] two_m: bool,
) {
    // Supports both SIMD32 (two_m=true: 8 planes, 4x2 owning 16x32 via c0..c3) and SIMD16
    // (two_m=false: 16 planes, 8x2 owning 8x32 via c0..c1). Comptime specialization keeps
    // zero runtime branches and preserves pipelined a0/a1/b0/b1 loads before executes.
    const SH64_P0: usize = 4096usize;
    let x_base = if two_m {
        (p / 2usize) * 16usize * 64usize
    } else {
        (p / 2usize) * 8usize * 64usize
    };
    let w_base = (p % 2usize) * 32usize * 64usize;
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
    let mut b0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    #[unroll]
    for k_sub in 0..4usize {
        let k_off = k_sub * 16usize;
        cmma::load(&mut a0, sh_x.slice(x_base + k_off, SH64_P0), 64u32);
        if two_m {
            cmma::load(
                &mut a1,
                sh_x.slice(x_base + 8usize * 64usize + k_off, SH64_P0),
                64u32,
            );
        }
        cmma::load(&mut b0, sh_w.slice(w_base + k_off, SH64_P0), 64u32);
        cmma::load(
            &mut b1,
            sh_w.slice(w_base + 16usize * 64usize + k_off, SH64_P0),
            64u32,
        );
        cmma::execute(&a0, &b0, c0, c0);
        cmma::execute(&a0, &b1, c1, c1);
        if two_m {
            cmma::execute(&a1, &b0, c2, c2);
            cmma::execute(&a1, &b1, c3, c3);
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_xmx_2x2_tiles(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c0: &cmma::Matrix<f32>,
    c1: &cmma::Matrix<f32>,
    c2: &cmma::Matrix<f32>,
    c3: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    plane_dim: usize,
    b_base: usize,
    r_base: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
    #[comptime] two_m: bool,
) {
    let m0 = if two_m {
        b_base + (p / 2usize) * 16usize
    } else {
        b_base + (p / 2usize) * 8usize
    };
    let n0 = r_base + (p % 2usize) * 32usize;
    if two_m {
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
            m0,
            n0 + 16usize,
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
            m0 + 8usize,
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
            m0 + 8usize,
            n0 + 16usize,
            batch_u,
            rows_u,
            inv_x_scale,
        );
    } else {
        // SIMD16 (16 planes): two-wave epilogue reusing 8 x 128-f32 slots in `sh_out`.
        if p < 8usize {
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
                m0,
                n0 + 16usize,
                batch_u,
                rows_u,
                inv_x_scale,
            );
        }
        sync_cube();
        if p >= 8usize {
            let slot = p - 8usize;
            store_xmx_tile(
                sh_out,
                out,
                c0,
                slot,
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
                slot,
                lane,
                plane_dim,
                m0,
                n0 + 16usize,
                batch_u,
                rows_u,
                inv_x_scale,
            );
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn load_q4k_direct_tile_64x64_pad0(
    raw_v4: &[Vector<u32, Const<4>>],
    sh_w: &mut Shared<[f16]>,
    w_r: usize,
    half: usize,
    r_base: usize,
    rows_u: usize,
    row_stride_v4: usize,
    blk: usize,
) {
    let gr = r_base + w_r;
    let valid = gr < rows_u;
    let sb = blk / 4usize;
    let chunk = blk % 4usize;
    let rb = gr * row_stride_v4;
    let sb_off = sb * 9usize;
    let q_off = sb_off + 1usize + chunk * 2usize + half;
    let hdr = if valid {
        raw_v4[rb + sb_off]
    } else {
        Vector::new(0u32)
    };
    let qv = if valid {
        raw_v4[rb + q_off]
    } else {
        Vector::new(0u32)
    };
    let dm = unpack_f16_pair(hdr.extract(0usize));
    let d = dm.extract(0usize);
    let dmin = dm.extract(1usize);
    let (sc0, m0, sc1, m1) = decode_q4k_direct_scales_gemm(
        hdr.extract(1usize),
        hdr.extract(2usize),
        hdr.extract(3usize),
        chunk,
    );
    let dd0 = d * f32::cast_from(sc0);
    let mm0 = dmin * f32::cast_from(m0);
    let dd1 = d * f32::cast_from(sc1);
    let mm1 = dmin * f32::cast_from(m1);
    let row_base = w_r * 64usize + half * 16usize;
    #[unroll]
    for wi in 0..4usize {
        let qw = qv.extract(wi);
        let b0 = qw & 0xFFu32;
        let b1 = (qw >> 8u32) & 0xFFu32;
        let b2 = (qw >> 16u32) & 0xFFu32;
        let b3 = (qw >> 24u32) & 0xFFu32;
        let off = row_base + wi * 4usize;
        sh_w[off] = f16::cast_from(f32::cast_from(b0 & 0x0Fu32) * dd0 - mm0);
        sh_w[off + 1usize] = f16::cast_from(f32::cast_from(b1 & 0x0Fu32) * dd0 - mm0);
        sh_w[off + 2usize] = f16::cast_from(f32::cast_from(b2 & 0x0Fu32) * dd0 - mm0);
        sh_w[off + 3usize] = f16::cast_from(f32::cast_from(b3 & 0x0Fu32) * dd0 - mm0);
        let off_hi = off + 32usize;
        sh_w[off_hi] = f16::cast_from(f32::cast_from(b0 >> 4u32) * dd1 - mm1);
        sh_w[off_hi + 1usize] = f16::cast_from(f32::cast_from(b1 >> 4u32) * dd1 - mm1);
        sh_w[off_hi + 2usize] = f16::cast_from(f32::cast_from(b2 >> 4u32) * dd1 - mm1);
        sh_w[off_hi + 3usize] = f16::cast_from(f32::cast_from(b3 >> 4u32) * dd1 - mm1);
    }
}

/// Intel Xe3 `64x64x64` XMX GEMM for raw GGML `Q4_K` (`CubeDim=256`, `20 KiB` SLM -> `2 WGs/core`).
/// Overlaps `X` (`tid 0..128`) and `W` (`tid 128..256`) loads with zero wave divergence.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q4k_direct_xmx_64x64_bk64_256t_kernel(
    raw_v4: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] two_m: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane_dim = PLANE_DIM as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 64usize;
    let row_stride_v4 = (cols_u / 256usize) * 9usize;

    let mut sh_x = Shared::<[f16]>::new_slice(4096usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4096usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();

    for blk in 0..k_tiles {
        if tid < 128usize {
            cmma_xmx_load_x_64x64_pad0(
                x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32, 128usize,
            );
        } else {
            let wt = tid - 128usize;
            load_q4k_direct_tile_64x64_pad0(
                raw_v4,
                &mut sh_w,
                wt / 2usize,
                wt % 2usize,
                r_base,
                rows_u,
                row_stride_v4,
                blk,
            );
        }
        sync_cube();
        cmma_xmx_step_bk64_256t_2x2(&sh_x, &sh_w, &c0, &c1, &c2, &c3, p, two_m);
        sync_cube();
    }
    store_xmx_2x2_tiles(
        &mut sh_out,
        out,
        &c0,
        &c1,
        &c2,
        &c3,
        p,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
        1.0f32,
        two_m,
    );
}

/// Fused Intel Xe3 Gate+Up+SwiGLU `64x64x32` (`CubeDim=256`, `16 KiB` SLM -> `3 WGs/core`, `2-sync`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q4k_direct_gate_up_swiglu_xmx_64x64_bk32_256t_kernel(
    g_raw: &[Vector<u32, Const<4>>],
    u_raw: &[Vector<u32, Const<4>>],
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
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let row_stride_v4 = (cols_u / 256usize) * 9usize;
    const SH32_P0: usize = 2048usize;

    let mut sh_x = Shared::<[f16]>::new_slice(SH32_P0);
    let mut sh_g = Shared::<[f16]>::new_slice(SH32_P0);
    let mut sh_u = Shared::<[f16]>::new_slice(SH32_P0);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let g0 = zero_xmx_acc();
    let g1 = zero_xmx_acc();
    let g2 = zero_xmx_acc();
    let g3 = zero_xmx_acc();
    let u0 = zero_xmx_acc();
    let u1 = zero_xmx_acc();
    let u2 = zero_xmx_acc();
    let u3 = zero_xmx_acc();

    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    let w_r = tid / 4usize;
    let w_kw = tid % 4usize;
    let is_hi = (w_kw & 2usize) != 0usize;
    let sub_w = w_kw & 1usize;
    let x_base = (p / 2usize) * 16usize * 32usize;
    let w_base = (p % 2usize) * 32usize * 32usize;

    for blk in 0..k_tiles {
        let sb = blk / 8usize;
        let in_sb = blk % 8usize;
        let chunk = in_sb / 2usize;
        let is_hi_nib = (in_sb & 1usize) != 0usize;
        let sb_off = sb * 9usize;
        let q_off = sb_off + 1usize + chunk * 2usize + select(is_hi, 1usize, 0usize);

        #[unroll]
        for pass in 0..2usize {
            let m = pass * 32usize + x_r0;
            let gb = b_base + m;
            let xv = if gb < batch_u {
                x[gb * vec4_cols + blk * 8usize + x_kv]
            } else {
                Vector::new(0.0f32)
            };
            let off = m * 32usize + x_kv * 4usize;
            sh_x[off] = f16::cast_from(xv.extract(0usize));
            sh_x[off + 1usize] = f16::cast_from(xv.extract(1usize));
            sh_x[off + 2usize] = f16::cast_from(xv.extract(2usize));
            sh_x[off + 3usize] = f16::cast_from(xv.extract(3usize));
        }

        let gr = r_base + w_r;
        let valid = gr < rows_u;
        let rb = gr * row_stride_v4;
        let gh = if valid {
            g_raw[rb + sb_off]
        } else {
            Vector::new(0u32)
        };
        let gq = if valid {
            g_raw[rb + q_off]
        } else {
            Vector::new(0u32)
        };
        let uh = if valid {
            u_raw[rb + sb_off]
        } else {
            Vector::new(0u32)
        };
        let uq = if valid {
            u_raw[rb + q_off]
        } else {
            Vector::new(0u32)
        };
        let gdm = unpack_f16_pair(gh.extract(0usize));
        let udm = unpack_f16_pair(uh.extract(0usize));
        let (gs0, gm0, gs1, gm1) = decode_q4k_direct_scales_gemm(
            gh.extract(1usize),
            gh.extract(2usize),
            gh.extract(3usize),
            chunk,
        );
        let (us0, um0, us1, um1) = decode_q4k_direct_scales_gemm(
            uh.extract(1usize),
            uh.extract(2usize),
            uh.extract(3usize),
            chunk,
        );
        let gd = gdm.extract(0usize) * f32::cast_from(select(is_hi_nib, gs1, gs0));
        let gm = gdm.extract(1usize) * f32::cast_from(select(is_hi_nib, gm1, gm0));
        let ud = udm.extract(0usize) * f32::cast_from(select(is_hi_nib, us1, us0));
        let um = udm.extract(1usize) * f32::cast_from(select(is_hi_nib, um1, um0));
        let nib_sh = select(is_hi_nib, 4u32, 0u32);
        let off_w = w_r * 32usize + w_kw * 8usize;
        #[unroll]
        for wi in 0..2usize {
            let gw = select(sub_w == 0usize, gq.extract(wi), gq.extract(2usize + wi));
            let uw = select(sub_w == 0usize, uq.extract(wi), uq.extract(2usize + wi));
            #[unroll]
            for bi in 0..4usize {
                let sh = (bi * 8usize) as u32 + nib_sh;
                sh_g[off_w + wi * 4usize + bi] =
                    f16::cast_from(f32::cast_from((gw >> sh) & 0x0Fu32) * gd - gm);
                sh_u[off_w + wi * 4usize + bi] =
                    f16::cast_from(f32::cast_from((uw >> sh) & 0x0Fu32) * ud - um);
            }
        }
        sync_cube();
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
        let mut b0 = unsafe {
            cmma::Matrix::<f16>::uninitialized(
                MatrixIdent::B,
                8usize,
                16usize,
                16usize,
                MatrixLayout::ColMajor,
            )
        };
        let mut b1 = unsafe {
            cmma::Matrix::<f16>::uninitialized(
                MatrixIdent::B,
                8usize,
                16usize,
                16usize,
                MatrixLayout::ColMajor,
            )
        };
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a0, sh_x.slice(x_base + k_off, SH32_P0), 32u32);
            cmma::load(
                &mut a1,
                sh_x.slice(x_base + 8usize * 32usize + k_off, SH32_P0),
                32u32,
            );
            cmma::load(&mut b0, sh_g.slice(w_base + k_off, SH32_P0), 32u32);
            cmma::load(
                &mut b1,
                sh_g.slice(w_base + 16usize * 32usize + k_off, SH32_P0),
                32u32,
            );
            cmma::execute(&a0, &b0, &g0, &g0);
            cmma::execute(&a0, &b1, &g1, &g1);
            cmma::execute(&a1, &b0, &g2, &g2);
            cmma::execute(&a1, &b1, &g3, &g3);
            cmma::load(&mut b0, sh_u.slice(w_base + k_off, SH32_P0), 32u32);
            cmma::load(
                &mut b1,
                sh_u.slice(w_base + 16usize * 32usize + k_off, SH32_P0),
                32u32,
            );
            cmma::execute(&a0, &b0, &u0, &u0);
            cmma::execute(&a0, &b1, &u1, &u1);
            cmma::execute(&a1, &b0, &u2, &u2);
            cmma::execute(&a1, &b1, &u3, &u3);
        }
        sync_cube();
    }
    let m0 = b_base + (p / 2usize) * 16usize;
    let n0 = r_base + (p % 2usize) * 32usize;
    store_xmx_tile_swiglu(
        &mut sh_out,
        out,
        &g0,
        &u0,
        p,
        lane,
        plane_dim,
        m0,
        n0,
        batch_u,
        rows_u,
    );
    store_xmx_tile_swiglu(
        &mut sh_out,
        out,
        &g1,
        &u1,
        p,
        lane,
        plane_dim,
        m0,
        n0 + 16usize,
        batch_u,
        rows_u,
    );
    store_xmx_tile_swiglu(
        &mut sh_out,
        out,
        &g2,
        &u2,
        p,
        lane,
        plane_dim,
        m0 + 8usize,
        n0,
        batch_u,
        rows_u,
    );
    store_xmx_tile_swiglu(
        &mut sh_out,
        out,
        &g3,
        &u3,
        p,
        lane,
        plane_dim,
        m0 + 8usize,
        n0 + 16usize,
        batch_u,
        rows_u,
    );
}

/// Intel Xe3 `64x64x64` XMX GEMM for `Q4_K` SoA (`CubeDim=256`, `20 KiB` SLM, `2x2`, overlapped loads).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q4k_soa_xmx_64x64_bk64_256t_kernel(
    qs: &[u32],
    scales_mins: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] two_m: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane_dim = PLANE_DIM as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 64usize;
    let qs_stride = (cols_u / 256usize) * 32usize;
    let spr_f16 = (cols_u / 256usize) * 16usize;

    let mut sh_x = Shared::<[f16]>::new_slice(4096usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4096usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();

    for blk in 0..k_tiles {
        if tid < 128usize {
            cmma_xmx_load_x_64x64_pad0(
                x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32, 128usize,
            );
        } else {
            let wt = tid - 128usize;
            let w_r0 = wt / 8usize;
            let w_kc = wt % 8usize;
            let sb = blk / 4usize;
            let chunk = blk % 4usize;
            let sm_off = sb * 16usize + chunk * 4usize;
            let q_off = sb * 32usize + chunk * 8usize + w_kc;
            #[unroll]
            for pass in 0..4usize {
                let lr = pass * 16usize + w_r0;
                let gr = r_base + lr;
                let valid = gr < rows_u;
                let d0 = if valid {
                    f32::cast_from(scales_mins[gr * spr_f16 + sm_off])
                } else {
                    0.0f32
                };
                let m0 = if valid {
                    f32::cast_from(scales_mins[gr * spr_f16 + sm_off + 1usize])
                } else {
                    0.0f32
                };
                let d1 = if valid {
                    f32::cast_from(scales_mins[gr * spr_f16 + sm_off + 2usize])
                } else {
                    0.0f32
                };
                let m1 = if valid {
                    f32::cast_from(scales_mins[gr * spr_f16 + sm_off + 3usize])
                } else {
                    0.0f32
                };
                let qw = if valid {
                    qs[gr * qs_stride + q_off]
                } else {
                    0u32
                };
                let b0 = qw & 0xFFu32;
                let b1 = (qw >> 8u32) & 0xFFu32;
                let b2 = (qw >> 16u32) & 0xFFu32;
                let b3 = (qw >> 24u32) & 0xFFu32;
                let off = lr * 64usize + w_kc * 4usize;
                sh_w[off] = f16::cast_from(f32::cast_from(b0 & 0x0Fu32) * d0 - m0);
                sh_w[off + 1usize] = f16::cast_from(f32::cast_from(b1 & 0x0Fu32) * d0 - m0);
                sh_w[off + 2usize] = f16::cast_from(f32::cast_from(b2 & 0x0Fu32) * d0 - m0);
                sh_w[off + 3usize] = f16::cast_from(f32::cast_from(b3 & 0x0Fu32) * d0 - m0);
                sh_w[off + 32usize] = f16::cast_from(f32::cast_from(b0 >> 4u32) * d1 - m1);
                sh_w[off + 33usize] = f16::cast_from(f32::cast_from(b1 >> 4u32) * d1 - m1);
                sh_w[off + 34usize] = f16::cast_from(f32::cast_from(b2 >> 4u32) * d1 - m1);
                sh_w[off + 35usize] = f16::cast_from(f32::cast_from(b3 >> 4u32) * d1 - m1);
            }
        }
        sync_cube();
        cmma_xmx_step_bk64_256t_2x2(&sh_x, &sh_w, &c0, &c1, &c2, &c3, p, two_m);
        sync_cube();
    }
    store_xmx_2x2_tiles(
        &mut sh_out,
        out,
        &c0,
        &c1,
        &c2,
        &c3,
        p,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
        1.0f32,
        two_m,
    );
}

/// Intel Xe3 `64x64x64` XMX GEMM for `Q6_K` SoA (`CubeDim=256`, `20 KiB` SLM, `2x2`, overlapped loads).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q6k_soa_xmx_64x64_bk64_256t_kernel(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] two_m: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane_dim = PLANE_DIM as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let n_sub = (cols_u / 256usize) * 16usize;
    let k32 = cols_u / 32usize;
    let k_tiles = cols_u / 64usize;
    let ql_stride = n_sub * 2usize;

    let mut sh_x = Shared::<[f16]>::new_slice(4096usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4096usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();

    for blk in 0..k_tiles {
        if tid < 128usize {
            cmma_xmx_load_x_64x64_pad0(
                x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32, 128usize,
            );
        } else {
            let wt = tid - 128usize;
            let w_r0 = wt / 8usize;
            let w_kc = wt % 8usize;
            let sub_off = w_kc / 2usize;
            let wi = w_kc % 2usize;
            let qh_shift_base = (wi * 16usize) as u32;
            let s_idx = blk * 4usize + sub_off;
            let sc_idx = blk * 2usize + (sub_off / 2usize);
            let hi_sc = (sub_off & 1usize) != 0usize;
            #[unroll]
            for pass in 0..4usize {
                let lr = pass * 16usize + w_r0;
                let gr = r_base + lr;
                let valid = gr < rows_u;
                let sc_w = if valid {
                    scales[gr * k32 + sc_idx]
                } else {
                    0u32
                };
                let d = select(hi_sc, unpack_f16_hi(sc_w), unpack_f16_lo(sc_w));
                let qh_w = if valid { qh[gr * n_sub + s_idx] } else { 0u32 };
                let ql_w = if valid {
                    ql[gr * ql_stride + s_idx * 2usize + wi]
                } else {
                    0u32
                };
                let sh_off = lr * 64usize + w_kc * 8usize;
                #[unroll]
                for w_i in 0..8usize {
                    let l_sh = (w_i * 4usize) as u32;
                    let h_sh = qh_shift_base + (w_i * 2usize) as u32;
                    let q = ((ql_w >> l_sh) & 0x0Fu32) | (((qh_w >> h_sh) & 0x03u32) << 4u32);
                    sh_w[sh_off + w_i] = f16::cast_from((f32::cast_from(q) - 32.0f32) * d);
                }
            }
        }
        sync_cube();
        cmma_xmx_step_bk64_256t_2x2(&sh_x, &sh_w, &c0, &c1, &c2, &c3, p, two_m);
        sync_cube();
    }
    store_xmx_2x2_tiles(
        &mut sh_out,
        out,
        &c0,
        &c1,
        &c2,
        &c3,
        p,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
        1.0f32,
        two_m,
    );
}

/// Intel Xe3 `64x64x64` XMX GEMM for `Q8_0` SoA (`CubeDim=256`, `20 KiB` SLM, `2x2`, overlapped loads).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q8_0_soa_xmx_64x64_bk64_256t_kernel(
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
    #[comptime] two_m: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane_dim = PLANE_DIM as usize;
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
    let k_tiles = cols_u / 64usize;

    let mut sh_x = Shared::<[f16]>::new_slice(4096usize);
    let mut sh_w = Shared::<[f16]>::new_slice(4096usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();

    for blk in 0..k_tiles {
        if tid < 128usize {
            cmma_xmx_load_x_64x64_pad0(
                x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, x_scale, 128usize,
            );
        } else {
            let wt = tid - 128usize;
            let w_r0 = wt / 16usize;
            let w_kc = wt % 16usize;
            let sc_blk = blk * 2usize + (w_kc / 8usize);
            #[unroll]
            for pass in 0..8usize {
                let lr = pass * 8usize + w_r0;
                let gr = r_base + lr;
                let valid = gr < rows_u;
                let d = if valid {
                    f32::cast_from(scales[gr * spr_f16 + sc_blk])
                } else {
                    0.0f32
                };
                let qw = if valid {
                    qs[gr * qs_stride + blk * 16usize + w_kc]
                } else {
                    0u32
                };
                let sh_off = lr * 64usize + w_kc * 4usize;
                sh_w[sh_off] = f16::cast_from(sign_extend_i8(qw) * d);
                sh_w[sh_off + 1usize] = f16::cast_from(sign_extend_i8(qw >> 8u32) * d);
                sh_w[sh_off + 2usize] = f16::cast_from(sign_extend_i8(qw >> 16u32) * d);
                sh_w[sh_off + 3usize] = f16::cast_from(sign_extend_i8(qw >> 24u32) * d);
            }
        }
        sync_cube();
        cmma_xmx_step_bk64_256t_2x2(&sh_x, &sh_w, &c0, &c1, &c2, &c3, p, two_m);
        sync_cube();
    }
    store_xmx_2x2_tiles(
        &mut sh_out,
        out,
        &c0,
        &c1,
        &c2,
        &c3,
        p,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
        inv_x_scale,
        two_m,
    );
}

pub(super) fn try_gemm_q4k_direct_xmx(
    dev: &Device,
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
        || !raw_u32.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
    unsafe {
        if can_use_xmx_256t_pad0(dev) {
            gemm_q4k_direct_xmx_64x64_bk64_256t_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                raw_u32.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                dev.profile.plane_dim == 32,
            );
        } else {
            gemm_q4k_direct_xmx_64x64_bk64_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(128),
                raw_u32.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
    }
    dev.record_launch();
    true
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_gemm_q4k_direct_gate_up_swiglu_xmx(
    dev: &Device,
    g_raw: &GpuBuffer,
    u_raw: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_xmx(dev)
        || dev.profile.max_shared_mem_bytes < 24 * 1024
        || batch < 16
        || rows == 0
        || !cols.is_multiple_of(256)
        || !g_raw.len.is_multiple_of(4)
        || !u_raw.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
    unsafe {
        if dev.profile.plane_dim == 32 && can_use_xmx_256t_pad0(dev) {
            gemm_q4k_direct_gate_up_swiglu_xmx_64x64_bk32_256t_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                g_raw.as_vec4_arg(),
                u_raw.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        } else {
            gemm_q4k_direct_gate_up_swiglu_xmx_64x64_bk64_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(128),
                g_raw.as_vec4_arg(),
                u_raw.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
    }
    dev.record_launch();
    true
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_gemm_q6k_soa_xmx(
    dev: &Device,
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
        if can_use_xmx_256t_pad0(dev) {
            gemm_q6k_soa_xmx_64x64_bk64_256t_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                ql.as_arg(),
                qh.as_arg(),
                scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                dev.profile.plane_dim == 32,
            );
        } else {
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
    }
    dev.record_launch();
    true
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_gemm_q6k_gate_up_swiglu_xmx(
    dev: &Device,
    g_ql: &GpuBuffer,
    g_qh: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_ql: &GpuBuffer,
    u_qh: &GpuBuffer,
    u_scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_xmx(dev)
        || batch < 16
        || rows == 0
        || !cols.is_multiple_of(256)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
    unsafe {
        gemm_q6k_gate_up_swiglu_xmx_64x64_bk32_kernel::launch_unchecked(
            &dev.client,
            count,
            CubeDim::new_1d(128),
            g_ql.as_arg(),
            g_qh.as_arg(),
            g_scales.as_arg(),
            u_ql.as_arg(),
            u_qh.as_arg(),
            u_scales.as_arg(),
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
    dev: &Device,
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
        if can_use_xmx_256t_pad0(dev) && cols.is_multiple_of(64) {
            gemm_q8_0_soa_xmx_64x64_bk64_256t_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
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
                dev.profile.plane_dim == 32,
            );
        } else {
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

    let mut sh_x = Shared::<[f16]>::new_slice(SH32_LEN);
    let mut sh_w = Shared::<[f16]>::new_slice(SH32_LEN);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();
    let c4 = zero_xmx_acc();
    let c5 = zero_xmx_acc();
    let c6 = zero_xmx_acc();
    let c7 = zero_xmx_acc();

    // 128 threads: 16 rows x 8 u32 words (4 passes = 64 rows x 32 cols).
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
            let sh = select(is_hi_nib, 4u32, 0u32);
            let n0 = (qw >> sh) & 0x0Fu32;
            let n1 = (qw >> (8u32 + sh)) & 0x0Fu32;
            let n2 = (qw >> (16u32 + sh)) & 0x0Fu32;
            let n3 = (qw >> (24u32 + sh)) & 0x0Fu32;
            let sh_off = lr * LDK32 + w_kc * 4usize;
            sh_w[sh_off] = f16::cast_from(f32::cast_from(n0) * d - m);
            sh_w[sh_off + 1usize] = f16::cast_from(f32::cast_from(n1) * d - m);
            sh_w[sh_off + 2usize] = f16::cast_from(f32::cast_from(n2) * d - m);
            sh_w[sh_off + 3usize] = f16::cast_from(f32::cast_from(n3) * d - m);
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

    let mut sh_x = Shared::<[f16]>::new_slice(SH32_LEN);
    let mut sh_w = Shared::<[f16]>::new_slice(SH32_LEN);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();
    let c4 = zero_xmx_acc();
    let c5 = zero_xmx_acc();
    let c6 = zero_xmx_acc();
    let c7 = zero_xmx_acc();

    // 128 threads: 64 rows x 2 halves (each half unpacks 16 scalar f16 weights).
    let w_r0 = tid / 2usize;
    let w_half = tid % 2usize;
    let gr = r_base + w_r0;
    let valid = gr < rows_u;
    let row_sub_base = gr * n_sub;
    let sh_w_base = w_r0 * LDK32 + w_half * 16usize;
    let hb_base = (w_half * 16usize) as u32;

    for blk in 0..k_tiles {
        cmma_xmx_load_x_64x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        if valid {
            let idx = row_sub_base + blk;
            let sm = scales_mins[idx];
            let qh_w = qh[idx];
            let qs_v = qs[idx];
            let dm = unpack_f16_pair(sm);
            let d = dm.extract(0usize);
            let m = dm.extract(1usize);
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
            for n in 0..8usize {
                let sh_b = (n * 4usize) as u32;
                let v0 =
                    ((qw0 >> sh_b) & 0x0Fu32) | (((qh_w >> (hb_base + n as u32)) & 1u32) << 4u32);
                sh_w[sh_w_base + n] = f16::cast_from(d * f32::cast_from(v0) - m);
                let u0 = ((qw1 >> sh_b) & 0x0Fu32)
                    | (((qh_w >> (hb_base + (8usize + n) as u32)) & 1u32) << 4u32);
                sh_w[sh_w_base + 8usize + n] = f16::cast_from(d * f32::cast_from(u0) - m);
            }
        } else {
            let z = f16::new(0.0);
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
    dev: &Device,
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
        if can_use_xmx_256t_pad0(dev) {
            gemm_q4k_soa_xmx_64x64_bk64_256t_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                qs.as_arg(),
                scales_mins.as_f16_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                dev.profile.plane_dim == 32,
            );
        } else {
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
    }
    dev.record_launch();
    true
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_gemm_q5k_soa_xmx(
    dev: &Device,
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
