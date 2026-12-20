#[allow(unused_imports)]
use super::kquants::*;
#[allow(unused_imports)]
use super::q4_0::*;
#[allow(unused_imports)]
use super::q8_0_f16s::*;
#[allow(unused_imports)]
use super::q8_0_q8_1_base::*;
#[allow(unused_imports)]
use super::q8_0_q8_1_fused::*;

use crate::backend::{GpuBuffer, UmaDevice};
use crate::fp16_util::{unpack_bf16_hi, unpack_bf16_lo, unpack_f16_hi, unpack_f16_lo};

#[allow(unused_imports)]
use super::*;

/// Coalesced F32 GEMV supporting `1 <= batch <= 8` tokens simultaneously (weight reuse across batch).
#[cube(launch_unchecked)]
pub(super) fn gemv_f32_kernel(
    w: &[f32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = (CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;

    let mut acc = Array::<f32>::new(MAX_GEMV_BATCH);
    if (row as usize) < rows_u {
        let row_off = (row as usize) * cols_u;
        let mut k = lane;
        while k < cols_u {
            let wv = w[row_off + k];
            #[unroll]
            for b in 0..batch_u {
                acc[b] = acc[b] + wv * x[b * cols_u + k];
            }
            k += stride;
        }
    }

    #[unroll]
    for b in 0..batch_u {
        let sum = plane_sum(acc[b]);
        if (row as usize) < rows_u && UNIT_POS_PLANE == 0u32 {
            out[b * rows_u + (row as usize)] = sum;
        }
    }
}

/// Vectorized `batch == 1` F32 GEMV (`Vector<f32, Const<4>>` weights & activations).
#[cube(launch_unchecked)]
pub(super) fn gemv_f32_vec4_b1_kernel(
    w: &[Vector<f32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols_vec4: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cv4 = cols_vec4 as usize;
    let rows_u = rows as usize;

    let mut acc = 0.0f32;
    if row < rows_u {
        let row_off = row * cv4;
        let mut k = lane;
        while k < cv4 {
            let wv = w[row_off + k];
            let xv = x[k];
            acc = fma(wv.extract(0usize), xv.extract(0usize), acc);
            acc = fma(wv.extract(1usize), xv.extract(1usize), acc);
            acc = fma(wv.extract(2usize), xv.extract(2usize), acc);
            acc = fma(wv.extract(3usize), xv.extract(3usize), acc);
            k += stride;
        }
    }
    let sum = plane_sum(acc);
    if row < rows_u && UNIT_POS_PLANE == 0u32 {
        out[row] = sum;
    }
}

/// Vectorized Split-K `batch == 1` F32 GEMV (`CubeDim = 128`, 4 Wave32s cooperating on 1 row).
///
/// Increases CU occupancy on tall-skinny router matrices (e.g. `384 x 5120` DeepSeek-V4.1)
/// where 1 wave per row leaves most Strix Halo CUs idle.
#[cube(launch_unchecked)]
pub(super) fn gemv_f32_vec4_b1_splitk_kernel(
    w: &[Vector<f32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols_vec4: u32,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let wave = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let cv4 = cols_vec4 as usize;
    let rows_u = rows as usize;

    let mut sh = Shared::<[f32]>::new_slice(4usize);
    let mut acc = 0.0f32;
    if row < rows_u {
        let row_off = row * cv4;
        let mut k = tid;
        while k < cv4 {
            let wv = w[row_off + k];
            let xv = x[k];
            acc = fma(wv.extract(0usize), xv.extract(0usize), acc);
            acc = fma(wv.extract(1usize), xv.extract(1usize), acc);
            acc = fma(wv.extract(2usize), xv.extract(2usize), acc);
            acc = fma(wv.extract(3usize), xv.extract(3usize), acc);
            k += 128usize;
        }
    }
    let psum = plane_sum(acc);
    if lane == 0usize {
        sh[wave] = psum;
    }
    sync_cube();
    if tid == 0usize && row < rows_u {
        out[row] = sh[0usize] + sh[1usize] + sh[2usize] + sh[3usize];
    }
}

/// Coalesced packed-BF16 GEMV (`w` packs 2 bf16 weights per `u32`).
#[cube(launch_unchecked)]
pub(super) fn gemv_bf16_packed_kernel(
    w_packed: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = (CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let words_per_row = cols_u / 2usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;

    let mut acc = Array::<f32>::new(MAX_GEMV_BATCH);
    if (row as usize) < rows_u {
        let row_off = (row as usize) * words_per_row;
        let mut w_idx = lane;
        while w_idx < words_per_row {
            let word = w_packed[row_off + w_idx];
            let w0 = unpack_bf16_lo(word);
            let w1 = unpack_bf16_hi(word);
            let k0 = w_idx * 2usize;
            #[unroll]
            for b in 0..batch_u {
                let x_base = b * cols_u + k0;
                acc[b] = fma(w1, x[x_base + 1usize], fma(w0, x[x_base], acc[b]));
            }
            w_idx += stride;
        }
    }

    #[unroll]
    for b in 0..batch_u {
        let sum = plane_sum(acc[b]);
        if (row as usize) < rows_u && UNIT_POS_PLANE == 0u32 {
            out[b * rows_u + (row as usize)] = sum;
        }
    }
}

/// Coalesced packed-F16 GEMV (`w` packs 2 f16 weights per `u32`).
#[cube(launch_unchecked)]
pub(super) fn gemv_f16_packed_kernel(
    w_packed: &[u32],
    x: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] batch: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = (CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let words_per_row = cols_u / 2usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;

    let mut acc = Array::<f32>::new(MAX_GEMV_BATCH);
    if (row as usize) < rows_u {
        let row_off = (row as usize) * words_per_row;
        let mut w_idx = lane;
        while w_idx < words_per_row {
            let word = w_packed[row_off + w_idx];
            let w0 = unpack_f16_lo(word);
            let w1 = unpack_f16_hi(word);
            let k0 = w_idx * 2usize;
            #[unroll]
            for b in 0..batch_u {
                let x_base = b * cols_u + k0;
                acc[b] = acc[b] + w0 * x[x_base] + w1 * x[x_base + 1usize];
            }
            w_idx += stride;
        }
    }

    #[unroll]
    for b in 0..batch_u {
        let sum = plane_sum(acc[b]);
        if (row as usize) < rows_u && UNIT_POS_PLANE == 0u32 {
            out[b * rows_u + (row as usize)] = sum;
        }
    }
}

/// Vectorized Split-K `batch == 1` F32 GEMV (`CubeDim = 128`, 4 Wave32s cooperating on 1 row).
/// Opt-in from [`gemv_f32`] via `DUBU_F32_SPLITK=1`.
pub fn gemv_f32_splitk(
    dev: &UmaDevice,
    w: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    assert!(
        dev.has_fixed_plane_dim(32)
            && cols.is_multiple_of(16)
            && w.len.is_multiple_of(4)
            && x.len.is_multiple_of(4)
    );
    unsafe {
        gemv_f32_vec4_b1_splitk_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(128),
            w.as_vec4_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            (cols / 4) as u32,
        );
    }
    dev.record_launch();
}

pub fn gemv_f32(
    dev: &UmaDevice,
    w: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    assert!((1..=MAX_GEMV_BATCH).contains(&batch));
    if batch == 1
        && dev.has_fixed_plane_dim(32)
        && rows <= 1024
        && cols >= 2048
        && cols.is_multiple_of(16)
        && w.len.is_multiple_of(4)
        && x.len.is_multiple_of(4)
        && std::env::var_os("DUBU_F32_SPLITK").is_some()
    {
        gemv_f32_splitk(dev, w, x, out, rows, cols);
        return;
    }
    if batch == 1 && cols.is_multiple_of(16) && w.len.is_multiple_of(4) && x.len.is_multiple_of(4) {
        let desired_cdim = (dev.profile.plane_dim.max(1) * 2).min(dev.max_units_per_cube);
        let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 1);
        unsafe {
            gemv_f32_vec4_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                w.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                (cols / 4) as u32,
                cubes_x,
            );
        }
        dev.record_launch();
        return;
    }
    let (cube_dim, cubes_x, cubes_y) = gemv_grid(dev, rows);
    unsafe {
        gemv_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            w.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

pub fn gemv_f16_packed(
    dev: &UmaDevice,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    assert!((1..=MAX_GEMV_BATCH).contains(&batch));
    let (cube_dim, cubes_x, cubes_y) = gemv_grid(dev, rows);
    unsafe {
        gemv_f16_packed_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            w_packed.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

pub fn gemv_bf16_packed(
    dev: &UmaDevice,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) {
    assert!((1..=MAX_GEMV_BATCH).contains(&batch));
    let (cube_dim, cubes_x, cubes_y) = gemv_grid(dev, rows);
    unsafe {
        gemv_bf16_packed_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            w_packed.as_arg(),
            x.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn batched_head_gemv_f32_kernel(
    w: &[f32],
    x: &[f32],
    out: &mut [f32],
    n_heads: u32,
    rows_per_head: u32,
    cols_per_head: u32,
    out_head_stride: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let r = (CUBE_POS_X * n_planes + PLANE_POS) as usize;
    let h = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let nh = n_heads as usize;
    let rph = rows_per_head as usize;
    let cph = cols_per_head as usize;
    let w_off = (h * rph + r) * cph;
    let x_off = (t * nh + h) * cph;

    let mut acc = 0.0f32;
    if r < rph {
        let mut c = lane;
        while c < cph {
            acc = fma(w[w_off + c], x[x_off + c], acc);
            c += stride;
        }
    }
    let s = plane_sum(acc);
    if UNIT_POS_PLANE == 0u32 && r < rph {
        out[(t * nh + h) * (out_head_stride as usize) + r] = s;
    }
}

/// Launch batched per-head `F32` projection (`[batch, n_heads, cols] -> [batch, n_heads, out_head_stride]`).
#[allow(clippy::too_many_arguments)]
pub fn batched_head_gemv_f32(
    dev: &UmaDevice,
    w: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_heads: usize,
    rows_per_head: usize,
    cols_per_head: usize,
    out_head_stride: usize,
) {
    if batch == 0 || n_heads == 0 || rows_per_head == 0 {
        return;
    }
    let pdim = dev.profile.plane_dim.max(32);
    let cube_dim = (pdim * 4).clamp(128, 256);
    let n_planes = cube_dim / pdim;
    let cubes_x = (rows_per_head as u32).div_ceil(n_planes).max(1);
    unsafe {
        batched_head_gemv_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, n_heads as u32, batch as u32),
            CubeDim::new_1d(cube_dim),
            w.as_arg(),
            x.as_arg(),
            out.as_arg(),
            n_heads as u32,
            rows_per_head as u32,
            cols_per_head as u32,
            out_head_stride as u32,
        );
    }
    dev.record_launch();
}
