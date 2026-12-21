#![allow(
    clippy::manual_is_multiple_of,
    clippy::assign_op_pattern,
    clippy::manual_clamp,
    clippy::unnecessary_cast
)]

pub mod activation;
pub mod attention;
pub mod backend;
pub mod conv;
pub mod deltanet;
pub mod embedding;
pub mod fp16_util;
pub mod gemm;
pub mod gemv;
#[cfg(all(feature = "hip", target_os = "linux"))]
pub mod hiprtc;
pub mod hyperconn;
pub mod indexer;
pub mod lora;
pub mod moe;
pub mod norm;
pub mod rope;
pub mod sampling;
pub mod shortconv;
pub mod uma_quant_kernels;

pub use backend::{
    BackendPreference, GpuBuffer, GpuGraph, GpuWeightBudgetGuard, KernelError, Result, UmaDevice,
};

use cubecl::prelude::*;

#[cube(launch_unchecked)]
fn stream_copy_vec4_kernel(
    src: &[Vector<f32, Const<4>>],
    dst: &mut [Vector<f32, Const<4>>],
    n_vec4: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (n_vec4 as usize) {
        dst[idx] = src[idx];
    }
}

#[cube(launch_unchecked)]
fn stream_read_vec4_kernel(
    src: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    n_vec4: u32,
    cubes_x: u32,
) {
    let tid = ABSOLUTE_POS as usize;
    let total_threads = (CUBE_COUNT_X * CUBE_COUNT_Y * CUBE_DIM_X) as usize;
    let n = n_vec4 as usize;
    let mut acc = Vector::<f32, Const<4>>::new(0.0f32);
    let mut i = tid;
    while i < n {
        acc = acc + src[i];
        i += total_threads;
    }
    let lane_sum =
        acc.extract(0usize) + acc.extract(1usize) + acc.extract(2usize) + acc.extract(3usize);
    let wg_sum = plane_sum(lane_sum);
    let wg_id = (CUBE_POS_Y * cubes_x + CUBE_POS_X) as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    if UNIT_POS_PLANE == 0u32 {
        out[wg_id * n_planes + (PLANE_POS as usize)] = wg_sum;
    }
}

/// Measure pure DRAM copy bandwidth (`src -> dst`, `2 * len * 4` bytes moved).
pub fn stream_copy_vec4(dev: &UmaDevice, src: &GpuBuffer, dst: &GpuBuffer, len_f32: usize) {
    let n_vec4 = (len_f32 / 4) as u32;
    let wg = 256u32;
    let total_cubes = n_vec4.div_ceil(wg).max(1);
    let cubes_x = total_cubes.min(65535);
    let cubes_y = total_cubes.div_ceil(cubes_x);
    unsafe {
        stream_copy_vec4_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(wg),
            src.as_vec4_arg(),
            dst.as_vec4_arg(),
            n_vec4,
        );
    }
    dev.record_launch();
}

/// Measure pure DRAM read bandwidth (`src` -> tiny partial sums, `len * 4` bytes read).
pub fn stream_read_vec4(dev: &UmaDevice, src: &GpuBuffer, scratch: &GpuBuffer, len_f32: usize) {
    let n_vec4 = (len_f32 / 4) as u32;
    let wg = 256u32
        .max(dev.profile.plane_dim)
        .min(dev.max_units_per_cube);
    let total_cubes = (n_vec4 / 4).div_ceil(wg).clamp(1, 8192);
    let cubes_x = total_cubes.min(65535);
    let cubes_y = total_cubes.div_ceil(cubes_x);
    unsafe {
        stream_read_vec4_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(wg),
            src.as_vec4_arg(),
            scratch.as_arg(),
            n_vec4,
            cubes_x,
        );
    }
    dev.record_launch();
}

#[cfg(test)]
mod tests;
