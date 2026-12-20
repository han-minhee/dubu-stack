use crate::backend::{GpuBuffer, UmaDevice};
use cubecl::prelude::cmma::{self, MatrixLayout};
use cubecl::prelude::*;

mod cmma8_metal;
mod cmma_i8;
mod f32_f16;
mod kquants;
mod tile_helpers;
mod wmma_q8;

pub(crate) use cmma8_metal::cmma8_64x64_step_bk32;
pub(crate) use cmma8_metal::cmma8_load_x_64x32;
pub(crate) use cmma8_metal::store_cmma8_64x64_tiles;
pub use f32_f16::gemm_bf16_packed;
pub use f32_f16::gemm_f16_packed;
pub use f32_f16::gemm_f32;
pub use kquants::gemm_q4_0_soa;
pub use kquants::gemm_q4k_soa;
pub use kquants::gemm_q5k_soa;
pub use kquants::gemm_q6k_soa;
pub(crate) use tile_helpers::load_x_tile_64x32_f32_vec4;
pub(crate) use tile_helpers::store_tile_64x64;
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
pub(crate) fn swizzle_tile_index(bx: usize, by: usize, n_tiles: usize, m_tiles: usize) -> usize {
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
pub(crate) fn swizzle_tile_packed() -> usize {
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
pub(crate) fn store_wmma_tile_f32(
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

fn reduce_gemm_ksplit(
    dev: &UmaDevice,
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
    static MODE: std::sync::OnceLock<GemmModeOverride> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("DUBU_GEMM_MODE")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("cmma_i8") => GemmModeOverride::CmmaI8,
            Some("wmma_f16") => GemmModeOverride::WmmaF16,
            Some("wmma_bf16") => GemmModeOverride::WmmaBf16,
            Some("dp4a") => GemmModeOverride::Dp4a,
            _ => GemmModeOverride::Auto,
        }
    })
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
    let tiles = m_tiles * n_tiles;
    if tiles < 50
        && cols >= 4096
        && k_units >= 8
        && let Some(ps) = partial_scratch
        && ps.len >= batch * rows * 4
    {
        4u32
    } else if tiles < 90
        && cols >= 4096
        && k_units >= 4
        && let Some(ps) = partial_scratch
        && ps.len >= batch * rows * 2
    {
        2u32
    } else {
        1u32
    }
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
}
