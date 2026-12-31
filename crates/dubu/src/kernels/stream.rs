use crate::kernels::backend::{Device, GpuBuffer};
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
    #[comptime] unroll4: bool,
) {
    let tid = ABSOLUTE_POS as usize;
    let total_threads = (CUBE_COUNT_X * CUBE_COUNT_Y * CUBE_DIM_X) as usize;
    let n = n_vec4 as usize;
    let acc = if unroll4 {
        // 4-way unrolled accumulators keep 4 independent 128-bit DRAM reads in flight per thread
        // (2.31x on Adreno X2-90; gated off on rocm-hip where single-stream read hits 239.6 GB/s).
        let mut acc0 = Vector::<f32, Const<4>>::new(0.0f32);
        let mut acc1 = Vector::<f32, Const<4>>::new(0.0f32);
        let mut acc2 = Vector::<f32, Const<4>>::new(0.0f32);
        let mut acc3 = Vector::<f32, Const<4>>::new(0.0f32);
        let mut i = tid;
        let stride4 = total_threads * 4usize;
        let triple = total_threads * 3usize;
        while n > triple && i < n - triple {
            acc0 = acc0 + src[i];
            acc1 = acc1 + src[i + total_threads];
            acc2 = acc2 + src[i + total_threads * 2usize];
            acc3 = acc3 + src[i + triple];
            i += stride4;
        }
        while i < n {
            acc0 = acc0 + src[i];
            i += total_threads;
        }
        (acc0 + acc1) + (acc2 + acc3)
    } else {
        let mut acc0 = Vector::<f32, Const<4>>::new(0.0f32);
        let mut i = tid;
        while i < n {
            acc0 = acc0 + src[i];
            i += total_threads;
        }
        acc0
    };
    let lane_sum =
        (acc.extract(0usize) + acc.extract(1usize)) + (acc.extract(2usize) + acc.extract(3usize));
    let wg_sum = plane_sum(lane_sum);
    let wg_id = (CUBE_POS_Y * cubes_x + CUBE_POS_X) as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    if UNIT_POS_PLANE == 0u32 {
        out[wg_id * n_planes + (PLANE_POS as usize)] = wg_sum;
    }
}

/// Measure pure DRAM copy bandwidth (`src -> dst`, `2 * len * 4` bytes moved).
pub fn stream_copy_vec4(dev: &Device, src: &GpuBuffer, dst: &GpuBuffer, len_f32: usize) {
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
pub fn stream_read_vec4(dev: &Device, src: &GpuBuffer, scratch: &GpuBuffer, len_f32: usize) {
    let n_vec4 = (len_f32 / 4) as u32;
    let wg = 256u32
        .max(dev.profile.plane_dim)
        .min(dev.max_units_per_cube);
    let total_cubes = (n_vec4 / 4).div_ceil(wg).clamp(1, 8192);
    let cubes_x = total_cubes.min(65535);
    let cubes_y = total_cubes.div_ceil(cubes_x);
    let unroll4 = dev.profile.backend_name != "rocm-hip";
    unsafe {
        stream_read_vec4_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(wg),
            src.as_vec4_arg(),
            scratch.as_arg(),
            n_vec4,
            cubes_x,
            unroll4,
        );
    }
    dev.record_launch();
}
