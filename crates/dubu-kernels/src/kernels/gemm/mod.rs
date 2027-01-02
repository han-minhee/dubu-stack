use crate::kernels::backend::{Device, GpuBuffer};
use cubecl::prelude::cmma::{self, MatrixLayout};
use cubecl::prelude::*;

mod cmma8_metal;
mod cmma_i8;
mod cmma_xmx;
mod f32_f16;
mod kquants;
mod tile_helpers;
mod wmma_128;
mod wmma_q8;

pub use cmma_xmx::DitQuantDispatch;
pub use cmma_xmx::IntelXmxCoopWMode;
pub use cmma_xmx::can_use_xmx;
pub use cmma_xmx::can_use_xmx_i8;
pub use cmma_xmx::can_use_xmx_rq_bk64_256t;
pub use cmma_xmx::cmma_xmx_load_x_64x32;
pub use cmma_xmx::cmma_xmx_step_bk32;
pub use cmma_xmx::fp8_e4m3fn_decode_f32_host;
pub use cmma_xmx::i8_byte_decode_f32_host;
pub use cmma_xmx::intel_xmx_coop_w_mode;
pub use cmma_xmx::select_dit_quant_dispatch;
pub use cmma_xmx::store_xmx_64x64_tiles;
pub use cmma_xmx::try_gemm_fp8_e4m3_xmx_or_tiled;
pub use cmma_xmx::try_gemm_w8a8_per_row_xmx_or_tiled;
pub use cmma_xmx::zero_xmx_acc;
pub use cmma8_metal::cmma8_8x8_step_bk32;
pub use cmma8_metal::cmma8_16x8_step_bk32;
pub use cmma8_metal::cmma8_16x16_step_bk32;
pub use cmma8_metal::cmma8_64x32_4sg_step_bk64;
pub use cmma8_metal::cmma8_64x64_step_bk32;
pub use cmma8_metal::cmma8_load_x_8x32_256t;
pub use cmma8_metal::cmma8_load_x_16x32_256t;
pub use cmma8_metal::cmma8_load_x_32x32;
pub use cmma8_metal::cmma8_load_x_32x64_128t;
pub use cmma8_metal::cmma8_load_x_64x32;
pub use cmma8_metal::store_cmma8_8x8_tile;
pub use cmma8_metal::store_cmma8_16x8_tiles;
pub use cmma8_metal::store_cmma8_16x16_tiles;
pub use cmma8_metal::store_cmma8_64x64_tiles;
pub use f32_f16::gemm_bf16_packed;
pub use f32_f16::gemm_f16_packed;
pub use f32_f16::gemm_f32;
pub use kquants::gemm_q4_0_soa;
pub use kquants::gemm_q4k_direct;
pub use kquants::gemm_q4k_direct_gate_up_swiglu_wmma;
pub use kquants::gemm_q4k_soa;
pub use kquants::gemm_q5k_soa;
pub use kquants::gemm_q6k_gate_up_swiglu_wmma;
pub use kquants::gemm_q6k_soa;
pub use kquants::try_gemm_q4k_soa_gate_up_swiglu_metal;
pub use kquants::{
    Q4kPrefillDp4aMode, Q4kPrefillModel, Q4kPrefillModelGuard, Q4kPrefillProj, Q4kPrefillSite,
    gemm_q4k_soa_dp4a, q4k_prefill_dp4a_mode, q4k_prefill_dp4a_ready,
    q4k_prefill_dp4a_site_allowed,
};
pub use tile_helpers::load_x_tile_64x32_f32_vec4;
pub use tile_helpers::store_tile_64x64;
pub use wmma_q8::gemm_q8_0_gate_up_swiglu_wmma;
pub use wmma_q8::gemm_q8_0_q8_1_hc_up_collapse_q8_1;
pub use wmma_q8::gemm_q8_0_soa;
pub use wmma_q8::gemm_q8_0_soa_strided;
pub use wmma_q8::gemm_q8_0_soa_with_prequantized_scratch;
pub use wmma_q8::gemm_q8_0_soa_with_scratch;

/// Branchless IEEE-754 magic-constant signed `Q4_0` nibble conversion (`(nib & 0xF) - 8.0`).
#[cube]
fn u4_to_f32_signed_magic(nib: u32) -> f32 {
    f32::reinterpret(0x4B00_0000u32 | (nib & 0x0Fu32)) - 8388616.0f32
}

#[cube]
fn pack_f32_vec4(a: f32, b: f32, c: f32, d: f32) -> Vector<f32, Const<4>> {
    let mut v = Vector::<f32, Const<4>>::empty();
    v.insert(0usize, a);
    v.insert(1usize, b);
    v.insert(2usize, c);
    v.insert(3usize, d);
    v
}

#[cube]
fn u6_to_f32_signed_magic(q: u32) -> f32 {
    f32::reinterpret(0x4B00_0000u32 | (q & 0x3Fu32)) - 8388640.0f32
}

#[cube]
fn u4_to_f32_unsigned_magic(nib: u32) -> f32 {
    f32::reinterpret(0x4B00_0000u32 | (nib & 0x0Fu32)) - 8388608.0f32
}

#[cfg(test)]
pub fn swizzle_tile_index(bx: usize, by: usize, n_tiles: usize, m_tiles: usize) -> usize {
    if n_tiles >= 8 && m_tiles >= 2 {
        let linear = by * n_tiles + bx;
        let group_tiles = m_tiles * 8;
        let group_idx = linear / group_tiles;
        let in_group = linear % group_tiles;
        let n_start = group_idx * 8;
        let width = (n_tiles - n_start).min(8);
        let tm = in_group / width;
        let tn = n_start + (in_group % width);
        tm * n_tiles + tn
    } else if n_tiles >= 4 && m_tiles >= 2 {
        let linear = by * n_tiles + bx;
        let group_tiles = m_tiles * 4;
        let group_idx = linear / group_tiles;
        let in_group = linear % group_tiles;
        let n_start = group_idx * 4;
        let width = (n_tiles - n_start).min(4);
        let tm = in_group / width;
        let tn = n_start + (in_group % width);
        tm * n_tiles + tn
    } else {
        by * n_tiles + bx
    }
}

#[cube]
pub fn swizzle_tile_packed() -> usize {
    let n_tiles = CUBE_COUNT_X as usize;
    let m_tiles = CUBE_COUNT_Y as usize;
    if n_tiles >= 8usize && m_tiles >= 2usize {
        let linear = (CUBE_POS_Y as usize) * n_tiles + (CUBE_POS_X as usize);
        let group_tiles = m_tiles * 8usize;
        let group_idx = linear / group_tiles;
        let in_group = linear % group_tiles;
        let n_start = group_idx * 8usize;
        let rem_n = n_tiles - n_start;
        let width = select(rem_n < 8usize, rem_n, 8usize);
        let tm = in_group / width;
        let tn = n_start + (in_group % width);
        tm * n_tiles + tn
    } else if n_tiles >= 4usize && m_tiles >= 2usize {
        let linear = (CUBE_POS_Y as usize) * n_tiles + (CUBE_POS_X as usize);
        let group_tiles = m_tiles * 4usize;
        let group_idx = linear / group_tiles;
        let in_group = linear % group_tiles;
        let n_start = group_idx * 4usize;
        let rem_n = n_tiles - n_start;
        let width = select(rem_n < 4usize, rem_n, 4usize);
        let tm = in_group / width;
        let tn = n_start + (in_group % width);
        tm * n_tiles + tn
    } else {
        (CUBE_POS_Y as usize) * n_tiles + (CUBE_POS_X as usize)
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub fn store_wmma_tile_f32(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c_mat: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    b_tile: usize,
    r_tile: usize,
    batch_u: usize,
    rows_u: usize,
    out_base: usize,
    inv_x_scale: f32,
) {
    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        c_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let sh_base = p * 256usize;
    let plane_dim = PLANE_DIM as usize;
    let mut idx = lane;
    while idx < 256usize {
        let lm = idx / 16usize;
        let ln = idx % 16usize;
        let gm = b_tile + lm;
        let gn = r_tile + ln;
        if gm < batch_u && gn < rows_u {
            out[out_base + gm * rows_u + gn] = sh_out[sh_base + idx] * inv_x_scale;
        }
        idx += plane_dim;
    }
    sync_plane();
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_wmma_tile_f32_half(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c_mat: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    b_tile: usize,
    r_tile: usize,
    batch_u: usize,
    rows_u: usize,
    out_base: usize,
    inv_x_scale: f32,
) {
    // 8 planes share 4 x 256-f32 slots (1024 f32 total) in two 4-plane waves
    // so 64x128 BK=64 stays <= 32 KiB LDS for 2 WGs/CU occupancy.
    #[unroll]
    for phase in 0..2usize {
        let active = (p / 4usize) == phase;
        let sp = p % 4usize;
        if active {
            cmma::store(
                sh_out.slice_mut(sp * 256usize, (sp + 1usize) * 256usize),
                c_mat,
                16u32,
                MatrixLayout::RowMajor,
            );
        }
        sync_cube();
        if active {
            let sh_base = sp * 256usize;
            #[unroll]
            for e in 0..8usize {
                let idx = lane + e * 32usize;
                let lm = idx / 16usize;
                let ln = idx % 16usize;
                let gm = b_tile + lm;
                let gn = r_tile + ln;
                if gm < batch_u && gn < rows_u {
                    out[out_base + gm * rows_u + gn] = sh_out[sh_base + idx] * inv_x_scale;
                }
            }
        }
        sync_cube();
    }
}

/// Epilogue helper for `64x64` fused `gate + up + SwiGLU (+ optional block-32 FWHT)` WMMA kernels.
/// Processes one `16x64` row strip at `wt` using a `1024`-float `sh_out` buffer (`<= 32 KiB` total LDS).
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn store_gate_up_swiglu_16x64(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    g_mat: &cmma::Matrix<f32>,
    u_mat: &cmma::Matrix<f32>,
    p: usize,
    wm: usize,
    wn: usize,
    lane: usize,
    wm_target: usize,
    wt: usize,
    r_base: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
    #[comptime] fuse_fwht: bool,
) {
    let mut v0 = 0.0f32;
    let mut v1 = 0.0f32;
    let mut v2 = 0.0f32;
    let mut v3 = 0.0f32;
    let mut v4 = 0.0f32;
    let mut v5 = 0.0f32;
    let mut v6 = 0.0f32;
    let mut v7 = 0.0f32;
    if wm == wm_target {
        let sh_base = wn * 256usize;
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            g_mat,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        let g0 = sh_out[sh_base + lane] * inv_x_scale;
        let g1 = sh_out[sh_base + lane + 32usize] * inv_x_scale;
        let g2 = sh_out[sh_base + lane + 64usize] * inv_x_scale;
        let g3 = sh_out[sh_base + lane + 96usize] * inv_x_scale;
        let g4 = sh_out[sh_base + lane + 128usize] * inv_x_scale;
        let g5 = sh_out[sh_base + lane + 160usize] * inv_x_scale;
        let g6 = sh_out[sh_base + lane + 192usize] * inv_x_scale;
        let g7 = sh_out[sh_base + lane + 224usize] * inv_x_scale;
        sync_plane();
        cmma::store(
            sh_out.slice_mut(sh_base, sh_base + 256usize),
            u_mat,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        let u0 = sh_out[sh_base + lane] * inv_x_scale;
        let u1 = sh_out[sh_base + lane + 32usize] * inv_x_scale;
        let u2 = sh_out[sh_base + lane + 64usize] * inv_x_scale;
        let u3 = sh_out[sh_base + lane + 96usize] * inv_x_scale;
        let u4 = sh_out[sh_base + lane + 128usize] * inv_x_scale;
        let u5 = sh_out[sh_base + lane + 160usize] * inv_x_scale;
        let u6 = sh_out[sh_base + lane + 192usize] * inv_x_scale;
        let u7 = sh_out[sh_base + lane + 224usize] * inv_x_scale;
        v0 = (g0 / (1.0f32 + f32::exp(-g0))) * u0;
        v1 = (g1 / (1.0f32 + f32::exp(-g1))) * u1;
        v2 = (g2 / (1.0f32 + f32::exp(-g2))) * u2;
        v3 = (g3 / (1.0f32 + f32::exp(-g3))) * u3;
        v4 = (g4 / (1.0f32 + f32::exp(-g4))) * u4;
        v5 = (g5 / (1.0f32 + f32::exp(-g5))) * u5;
        v6 = (g6 / (1.0f32 + f32::exp(-g6))) * u6;
        v7 = (g7 / (1.0f32 + f32::exp(-g7))) * u7;
    }

    if fuse_fwht {
        sync_cube();
        if wm == wm_target {
            let wn16 = wn * 16usize;
            let idx0 = lane;
            sh_out[(idx0 / 16usize) * 64usize + wn16 + (idx0 % 16usize)] = v0;
            let idx1 = lane + 32usize;
            sh_out[(idx1 / 16usize) * 64usize + wn16 + (idx1 % 16usize)] = v1;
            let idx2 = lane + 64usize;
            sh_out[(idx2 / 16usize) * 64usize + wn16 + (idx2 % 16usize)] = v2;
            let idx3 = lane + 96usize;
            sh_out[(idx3 / 16usize) * 64usize + wn16 + (idx3 % 16usize)] = v3;
            let idx4 = lane + 128usize;
            sh_out[(idx4 / 16usize) * 64usize + wn16 + (idx4 % 16usize)] = v4;
            let idx5 = lane + 160usize;
            sh_out[(idx5 / 16usize) * 64usize + wn16 + (idx5 % 16usize)] = v5;
            let idx6 = lane + 192usize;
            sh_out[(idx6 / 16usize) * 64usize + wn16 + (idx6 % 16usize)] = v6;
            let idx7 = lane + 224usize;
            sh_out[(idx7 / 16usize) * 64usize + wn16 + (idx7 % 16usize)] = v7;
        }
        sync_cube();
        let blk32 = p % 2usize;
        let m_grp = p / 2usize;
        let orow = r_base + blk32 * 32usize + lane;
        let lane_u32 = lane as u32;
        #[unroll]
        for pass in 0..4usize {
            let lm = pass * 4usize + m_grp;
            let v = sh_out[lm * 64usize + blk32 * 32usize + lane];
            let rv = crate::kernels::quant::shuffle_fwht32_lane(v, lane_u32);
            let ot = wt + lm;
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = rv;
            }
        }
        sync_cube();
    } else {
        if wm == wm_target {
            let wr0 = r_base + wn * 16usize;
            let idx0 = lane;
            let ot0 = wt + (idx0 / 16usize);
            let oc0 = wr0 + (idx0 % 16usize);
            if ot0 < batch_u && oc0 < rows_u {
                out[ot0 * rows_u + oc0] = v0;
            }
            let idx1 = lane + 32usize;
            let ot1 = wt + (idx1 / 16usize);
            let oc1 = wr0 + (idx1 % 16usize);
            if ot1 < batch_u && oc1 < rows_u {
                out[ot1 * rows_u + oc1] = v1;
            }
            let idx2 = lane + 64usize;
            let ot2 = wt + (idx2 / 16usize);
            let oc2 = wr0 + (idx2 % 16usize);
            if ot2 < batch_u && oc2 < rows_u {
                out[ot2 * rows_u + oc2] = v2;
            }
            let idx3 = lane + 96usize;
            let ot3 = wt + (idx3 / 16usize);
            let oc3 = wr0 + (idx3 % 16usize);
            if ot3 < batch_u && oc3 < rows_u {
                out[ot3 * rows_u + oc3] = v3;
            }
            let idx4 = lane + 128usize;
            let ot4 = wt + (idx4 / 16usize);
            let oc4 = wr0 + (idx4 % 16usize);
            if ot4 < batch_u && oc4 < rows_u {
                out[ot4 * rows_u + oc4] = v4;
            }
            let idx5 = lane + 160usize;
            let ot5 = wt + (idx5 / 16usize);
            let oc5 = wr0 + (idx5 % 16usize);
            if ot5 < batch_u && oc5 < rows_u {
                out[ot5 * rows_u + oc5] = v5;
            }
            let idx6 = lane + 192usize;
            let ot6 = wt + (idx6 / 16usize);
            let oc6 = wr0 + (idx6 % 16usize);
            if ot6 < batch_u && oc6 < rows_u {
                out[ot6 * rows_u + oc6] = v6;
            }
            let idx7 = lane + 224usize;
            let ot7 = wt + (idx7 / 16usize);
            let oc7 = wr0 + (idx7 % 16usize);
            if ot7 < batch_u && oc7 < rows_u {
                out[ot7 * rows_u + oc7] = v7;
            }
        }
        sync_cube();
    }
}

/// Epilogue helper for `128x64` fused `gate + up + SwiGLU` WMMA kernels using per-wave `sh_out[p*256..]`
/// with ZERO `sync_cube()` barriers when `fuse_fwht == false`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn store_gate_up_swiglu_128x64_direct(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    g_mat: &cmma::Matrix<f32>,
    u_mat: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    b_tile: usize,
    r_tile: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
) {
    let sh_base = p * 256usize;
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        g_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let g0 = sh_out[sh_base + lane] * inv_x_scale;
    let g1 = sh_out[sh_base + lane + 32usize] * inv_x_scale;
    let g2 = sh_out[sh_base + lane + 64usize] * inv_x_scale;
    let g3 = sh_out[sh_base + lane + 96usize] * inv_x_scale;
    let g4 = sh_out[sh_base + lane + 128usize] * inv_x_scale;
    let g5 = sh_out[sh_base + lane + 160usize] * inv_x_scale;
    let g6 = sh_out[sh_base + lane + 192usize] * inv_x_scale;
    let g7 = sh_out[sh_base + lane + 224usize] * inv_x_scale;
    sync_plane();
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 256usize),
        u_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    #[unroll]
    for e in 0..8usize {
        let idx = lane + e * 32usize;
        let g = select(
            e < 4usize,
            select(
                e < 2usize,
                select(e == 0usize, g0, g1),
                select(e == 2usize, g2, g3),
            ),
            select(
                e < 6usize,
                select(e == 4usize, g4, g5),
                select(e == 6usize, g6, g7),
            ),
        );
        let u = sh_out[sh_base + idx] * inv_x_scale;
        let ot = b_tile + (idx / 16usize);
        let oc = r_tile + (idx % 16usize);
        if ot < batch_u && oc < rows_u {
            out[ot * rows_u + oc] = (g / (1.0f32 + f32::exp(-g))) * u;
        }
    }
    sync_plane();
}

/// Epilogue helper for `128x64` fused `gate + up + SwiGLU + block-32 FWHT` WMMA kernels.
/// Processes one `16x64` row strip for wave-pair `wm == wm_target` (`wn in 0..2`) using `sh_out[2048]`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn store_gate_up_swiglu_128x64_fwht_strip(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    g0_mat: &cmma::Matrix<f32>,
    u0_mat: &cmma::Matrix<f32>,
    g1_mat: &cmma::Matrix<f32>,
    u1_mat: &cmma::Matrix<f32>,
    p: usize,
    wm: usize,
    wn: usize,
    lane: usize,
    wm_target: usize,
    wt: usize,
    r_base: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
) {
    if wm == wm_target {
        let sc_base = wn * 256usize;
        // n_sub = 0 -> cols wn*32 .. wn*32+16
        cmma::store(
            sh_out.slice_mut(sc_base, sc_base + 256usize),
            g0_mat,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        let g0 = sh_out[sc_base + lane] * inv_x_scale;
        let g1 = sh_out[sc_base + lane + 32usize] * inv_x_scale;
        let g2 = sh_out[sc_base + lane + 64usize] * inv_x_scale;
        let g3 = sh_out[sc_base + lane + 96usize] * inv_x_scale;
        let g4 = sh_out[sc_base + lane + 128usize] * inv_x_scale;
        let g5 = sh_out[sc_base + lane + 160usize] * inv_x_scale;
        let g6 = sh_out[sc_base + lane + 192usize] * inv_x_scale;
        let g7 = sh_out[sc_base + lane + 224usize] * inv_x_scale;
        sync_plane();
        cmma::store(
            sh_out.slice_mut(sc_base, sc_base + 256usize),
            u0_mat,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        let col0 = wn * 32usize;
        let dst_off = 1024usize;
        sh_out[dst_off + (lane / 16usize) * 64usize + col0 + (lane % 16usize)] =
            (g0 / (1.0f32 + f32::exp(-g0))) * (sh_out[sc_base + lane] * inv_x_scale);
        let i1 = lane + 32usize;
        sh_out[dst_off + (i1 / 16usize) * 64usize + col0 + (i1 % 16usize)] =
            (g1 / (1.0f32 + f32::exp(-g1))) * (sh_out[sc_base + i1] * inv_x_scale);
        let i2 = lane + 64usize;
        sh_out[dst_off + (i2 / 16usize) * 64usize + col0 + (i2 % 16usize)] =
            (g2 / (1.0f32 + f32::exp(-g2))) * (sh_out[sc_base + i2] * inv_x_scale);
        let i3 = lane + 96usize;
        sh_out[dst_off + (i3 / 16usize) * 64usize + col0 + (i3 % 16usize)] =
            (g3 / (1.0f32 + f32::exp(-g3))) * (sh_out[sc_base + i3] * inv_x_scale);
        let i4 = lane + 128usize;
        sh_out[dst_off + (i4 / 16usize) * 64usize + col0 + (i4 % 16usize)] =
            (g4 / (1.0f32 + f32::exp(-g4))) * (sh_out[sc_base + i4] * inv_x_scale);
        let i5 = lane + 160usize;
        sh_out[dst_off + (i5 / 16usize) * 64usize + col0 + (i5 % 16usize)] =
            (g5 / (1.0f32 + f32::exp(-g5))) * (sh_out[sc_base + i5] * inv_x_scale);
        let i6 = lane + 192usize;
        sh_out[dst_off + (i6 / 16usize) * 64usize + col0 + (i6 % 16usize)] =
            (g6 / (1.0f32 + f32::exp(-g6))) * (sh_out[sc_base + i6] * inv_x_scale);
        let i7 = lane + 224usize;
        sh_out[dst_off + (i7 / 16usize) * 64usize + col0 + (i7 % 16usize)] =
            (g7 / (1.0f32 + f32::exp(-g7))) * (sh_out[sc_base + i7] * inv_x_scale);
        sync_plane();

        // n_sub = 1 -> cols wn*32+16 .. wn*32+32
        cmma::store(
            sh_out.slice_mut(sc_base, sc_base + 256usize),
            g1_mat,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        let h0 = sh_out[sc_base + lane] * inv_x_scale;
        let h1 = sh_out[sc_base + lane + 32usize] * inv_x_scale;
        let h2 = sh_out[sc_base + lane + 64usize] * inv_x_scale;
        let h3 = sh_out[sc_base + lane + 96usize] * inv_x_scale;
        let h4 = sh_out[sc_base + lane + 128usize] * inv_x_scale;
        let h5 = sh_out[sc_base + lane + 160usize] * inv_x_scale;
        let h6 = sh_out[sc_base + lane + 192usize] * inv_x_scale;
        let h7 = sh_out[sc_base + lane + 224usize] * inv_x_scale;
        sync_plane();
        cmma::store(
            sh_out.slice_mut(sc_base, sc_base + 256usize),
            u1_mat,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        let col1 = wn * 32usize + 16usize;
        sh_out[dst_off + (lane / 16usize) * 64usize + col1 + (lane % 16usize)] =
            (h0 / (1.0f32 + f32::exp(-h0))) * (sh_out[sc_base + lane] * inv_x_scale);
        sh_out[dst_off + (i1 / 16usize) * 64usize + col1 + (i1 % 16usize)] =
            (h1 / (1.0f32 + f32::exp(-h1))) * (sh_out[sc_base + i1] * inv_x_scale);
        sh_out[dst_off + (i2 / 16usize) * 64usize + col1 + (i2 % 16usize)] =
            (h2 / (1.0f32 + f32::exp(-h2))) * (sh_out[sc_base + i2] * inv_x_scale);
        sh_out[dst_off + (i3 / 16usize) * 64usize + col1 + (i3 % 16usize)] =
            (h3 / (1.0f32 + f32::exp(-h3))) * (sh_out[sc_base + i3] * inv_x_scale);
        sh_out[dst_off + (i4 / 16usize) * 64usize + col1 + (i4 % 16usize)] =
            (h4 / (1.0f32 + f32::exp(-h4))) * (sh_out[sc_base + i4] * inv_x_scale);
        sh_out[dst_off + (i5 / 16usize) * 64usize + col1 + (i5 % 16usize)] =
            (h5 / (1.0f32 + f32::exp(-h5))) * (sh_out[sc_base + i5] * inv_x_scale);
        sh_out[dst_off + (i6 / 16usize) * 64usize + col1 + (i6 % 16usize)] =
            (h6 / (1.0f32 + f32::exp(-h6))) * (sh_out[sc_base + i6] * inv_x_scale);
        sh_out[dst_off + (i7 / 16usize) * 64usize + col1 + (i7 % 16usize)] =
            (h7 / (1.0f32 + f32::exp(-h7))) * (sh_out[sc_base + i7] * inv_x_scale);
    }
    sync_cube();
    let blk32 = p % 2usize;
    let m_grp = p / 2usize;
    let orow = r_base + blk32 * 32usize + lane;
    let lane_u32 = lane as u32;
    #[unroll]
    for pass in 0..4usize {
        let lm = pass * 4usize + m_grp;
        let v = sh_out[1024usize + lm * 64usize + blk32 * 32usize + lane];
        let rv = crate::kernels::quant::shuffle_fwht32_lane(v, lane_u32);
        let ot = wt + lm;
        if ot < batch_u && orow < rows_u {
            out[ot * rows_u + orow] = rv;
        }
    }
    sync_cube();
}

#[cube(launch_unchecked)]
fn reduce_gemm_ksplit_kernel(
    partial: &[f32],
    out: &mut [f32],
    total: u32,
    #[comptime] ksplit: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let tot = total as usize;
    if idx < tot {
        let mut sum = 0.0f32;
        #[unroll]
        for k in 0..(ksplit as usize) {
            sum += partial[k * tot + idx];
        }
        out[idx] = sum;
    }
}

pub fn reduce_gemm_ksplit(
    dev: &Device,
    partial: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    k_split: u32,
) {
    let total = batch * rows;
    let cubes = (total as u32).div_ceil(256).max(1);
    unsafe {
        reduce_gemm_ksplit_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            partial.as_arg(),
            out.as_arg(),
            total as u32,
            k_split,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum GemmModeOverride {
    Auto,
    CmmaI8,
    WmmaF16,
    WmmaBf16,
    Dp4a,
}

fn uma_gemm_mode() -> GemmModeOverride {
    match crate::kernels::tunables::gemm_mode_raw() {
        Some("cmma_i8") => GemmModeOverride::CmmaI8,
        Some("wmma_f16") => GemmModeOverride::WmmaF16,
        Some("wmma_bf16") => GemmModeOverride::WmmaBf16,
        Some("dp4a") => GemmModeOverride::Dp4a,
        _ => GemmModeOverride::Auto,
    }
}

/// Pure host-testable kernel of [`pick_gemm_ksplit`]: picks 4-way, 2-way or no
/// split-K from the baseline tile grid and the partial scratch length (f32
/// elements, so `batch * rows * k_split`).
pub fn pick_gemm_ksplit_elems(
    partial_scratch_len: Option<usize>,
    m_tiles: usize,
    n_tiles: usize,
    k_units: usize,
    batch: usize,
    rows: usize,
    cols: usize,
) -> u32 {
    let tiles = m_tiles * n_tiles;
    if tiles < 50
        && cols >= 4096
        && k_units >= 8
        && let Some(ps_len) = partial_scratch_len
        && ps_len >= batch * rows * 4
    {
        4u32
    } else if tiles < 90
        && cols >= 4096
        && k_units >= 4
        && let Some(ps_len) = partial_scratch_len
        && ps_len >= batch * rows * 2
    {
        2u32
    } else {
        1u32
    }
}

fn pick_gemm_ksplit(
    partial_scratch: Option<&GpuBuffer>,
    m_tiles: usize,
    n_tiles: usize,
    k_units: usize,
    batch: usize,
    rows: usize,
    cols: usize,
) -> u32 {
    pick_gemm_ksplit_elems(
        partial_scratch.map(|ps| ps.len),
        m_tiles,
        n_tiles,
        k_units,
        batch,
        rows,
        cols,
    )
}

/// f16-WMMA baseline selection (`Auto` or explicit `wmma_f16`) for Q8_0SoA
/// scratch/prequantized GEMMs; mirrors the branches preceding T1 dispatch in
/// `gemm_q8_0_soa_with_scratch_inner`.
#[cfg(all(feature = "hip", target_os = "linux"))]
#[inline]
pub fn q8_gemm_f16_wmma_mode() -> bool {
    matches!(
        uma_gemm_mode(),
        GemmModeOverride::Auto | GemmModeOverride::WmmaF16
    )
}

/// Baseline CubeCL f16-WMMA `k_split` for a Q8_0SoA `with_scratch` /
/// `with_prequantized_scratch` GEMM. Mirrors `launch_wmma_q8_0`'s tile and
/// split-K selection; T1 and the fused gate/up kernel require `k_split == 1`
/// for bit-exact parity with that baseline.
#[cfg(all(feature = "hip", target_os = "linux"))]
#[inline]
pub fn q8_soa_baseline_ksplit(
    dev: &Device,
    partial_scratch: Option<&GpuBuffer>,
    batch: usize,
    rows: usize,
    cols: usize,
) -> u32 {
    let is_w32 = dev.plane_size_min == 32 && dev.profile.plane_dim == 32;
    let is_w64_uma = dev.profile.plane_dim == 64;
    let use_128 = if is_w32 {
        batch >= 192
    } else {
        batch >= 65 && is_w64_uma
    };
    let tile_m = if use_128 { 128 } else { 64 };
    let use_bk64 = !use_128
        && is_w32
        && cols.is_multiple_of(64)
        && dev.profile.max_shared_mem_bytes >= 48 * 1024;
    let m_tiles = batch.div_ceil(tile_m);
    let n_tiles = rows.div_ceil(128);
    let k_units = if use_bk64 { cols / 64 } else { cols / 32 };
    pick_gemm_ksplit(
        partial_scratch,
        m_tiles,
        n_tiles,
        k_units,
        batch,
        rows,
        cols,
    )
}

const TILE_M: usize = 16;
const TILE_N: usize = 16;
const TILE_K: usize = 16;
const BLK64_M: usize = 64;
const BLK64_N: usize = 64;
const BLK64_K: usize = 32;
const BLK_M: usize = 32;
const BLK_N: usize = 32;
const BLK_K: usize = 32;
const BLK_STRIDE: usize = 33;

#[cfg(test)]
mod tests {
    use super::swizzle_tile_index;

    #[test]
    fn swizzle_tile_packed_is_bijection_and_uses_group8() {
        for &(m_tiles, n_tiles) in &[(1usize, 10usize), (2, 4), (4, 6), (5, 8), (7, 19), (13, 33)] {
            let total = m_tiles * n_tiles;
            let mut seen = vec![false; total];
            for by in 0..m_tiles {
                for bx in 0..n_tiles {
                    let lin = swizzle_tile_index(bx, by, n_tiles, m_tiles);
                    assert!(lin < total, "oob lin={lin} total={total}");
                    assert!(!seen[lin], "duplicate tile {lin} at ({bx},{by})");
                    seen[lin] = true;
                }
            }
            assert!(seen.into_iter().all(|v| v));
        }
        // Verify GroupSize=8 grouping keeps first 8*m_tiles launches inside tn in 0..8.
        let (m, n) = (4usize, 19usize);
        for linear in 0..(m * 8) {
            let bx = linear % n;
            let by = linear / n;
            let lin = swizzle_tile_index(bx, by, n, m);
            let tn = lin % n;
            assert!(tn < 8, "expected first GroupSize=8 block tn<8, got {tn}");
        }
    }

    #[test]
    fn pick_gemm_ksplit_geometry_and_scratch_matrix() {
        use super::pick_gemm_ksplit_elems;
        // (tiles_m, tiles_n, k_units, batch, rows, cols, scratch_len, expected)
        type KsplitCase = (usize, usize, usize, usize, usize, usize, Option<usize>, u32);
        let cases: &[KsplitCase] = &[
            // 4-way: tiles < 50, cols >= 4096, k_units >= 8, len >= batch*rows*4.
            (4, 12, 8, 512, 1536, 4096, Some(512 * 1536 * 4), 4),
            (4, 12, 8, 512, 1536, 4096, Some(512 * 1536 * 2), 2),
            (4, 12, 8, 512, 1536, 4096, Some(512 * 1536 * 4 - 1), 2),
            (4, 12, 8, 512, 1536, 4096, Some(512 * 1536 * 2 - 1), 1),
            (4, 12, 8, 512, 1536, 4096, None, 1),
            // 4-way boundaries: tiles 49 vs 50, k_units 8 vs 7, cols 4096 vs 4095.
            (7, 7, 8, 128, 896, 4096, Some(128 * 896 * 4), 4),
            (5, 10, 8, 128, 1280, 4096, Some(128 * 1280 * 4), 2),
            (4, 12, 7, 512, 1536, 4096, Some(512 * 1536 * 4), 2),
            (4, 12, 8, 512, 1536, 4095, Some(512 * 1536 * 4), 1),
            // 2-way: tiles in [50, 90), cols >= 4096, k_units >= 4, len >= batch*rows*2.
            (4, 16, 4, 512, 2048, 4096, Some(512 * 2048 * 2), 2),
            (4, 16, 4, 512, 2048, 4096, Some(512 * 2048 * 2 - 1), 1),
            (4, 22, 100, 512, 2816, 6400, Some(512 * 2816 * 2), 2),
            (4, 22, 100, 512, 2816, 6400, Some(512 * 2816 * 4), 2),
            // 2-way boundaries: tiles 89 vs 90, k_units 4 vs 3, cols 4096 vs 4095.
            (1, 89, 8, 192, 11392, 4096, Some(192 * 11392 * 4), 2),
            (1, 90, 8, 192, 11520, 4096, Some(192 * 11520 * 4), 1),
            (4, 16, 3, 512, 2048, 4096, Some(512 * 2048 * 4), 1),
            (4, 16, 4, 512, 2048, 4095, Some(512 * 2048 * 4), 1),
            // no-scratch and non-4K cols never split.
            (4, 16, 128, 512, 2048, 8192, None, 1),
            (1, 3, 84, 100, 300, 5376, Some(100 * 300 * 4), 4),
            (4, 3, 256, 512, 260, 8192, Some(512 * 260 * 4), 4),
            (2, 42, 336, 100, 5376, 21504, Some(100 * 5376 * 4), 2),
            (1, 42, 336, 32, 5376, 21504, Some(32 * 5376 * 4), 4),
            (3, 42, 672, 191, 5376, 21504, Some(191 * 5376 * 4), 1),
        ];
        for &(tm, tn, ku, batch, rows, cols, ps, expected) in cases {
            assert_eq!(
                pick_gemm_ksplit_elems(ps, tm, tn, ku, batch, rows, cols),
                expected,
                "tiles={}x{} k_units={ku} batch={batch} rows={rows} cols={cols} ps={ps:?}",
                tm,
                tn
            );
        }
    }

    #[test]
    fn cuda_gemm_dispatch_predicates() {
        use super::cmma_i8::cmma_i8_backend_supported;
        use super::wmma_q8::wmma_q8_use_128_tile;

        // Shared<[u32]> INT8 CMMA is SPIR-V/WGPU-only; CUDA falls through to FP16/BF16 WMMA.
        assert!(!cmma_i8_backend_supported("cuda", true));
        assert!(cmma_i8_backend_supported("wgpu", true));
        assert!(cmma_i8_backend_supported("wgpu-vulkan", true));
        assert!(!cmma_i8_backend_supported("wgpu", false));

        // CUDA UMA (DGX Spark / GB10 / Jetson) promotes 128x128 at batch>=128 on wide rows;
        // discrete high-SM NVIDIA GPUs wait for batch>=192 to keep SMs saturated.
        assert!(wmma_q8_use_128_tile(true, false, true, 128, 4096));
        assert!(!wmma_q8_use_128_tile(true, false, true, 128, 1024));
        assert!(!wmma_q8_use_128_tile(true, false, false, 128, 4096));
        assert!(wmma_q8_use_128_tile(true, false, false, 192, 4096));
        assert!(wmma_q8_use_128_tile(false, true, false, 65, 4096));
    }
}
