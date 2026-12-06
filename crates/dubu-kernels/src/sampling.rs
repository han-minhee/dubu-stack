use cubecl::prelude::*;

use crate::backend::{GpuBuffer, UmaDevice};

const MAX_PLANES_PER_CUBE: usize = 32;

/// Single-cube GPU argmax over `vocab_size` logits -> writes 1 `u32` token ID.
/// Transfers only 4 bytes back to the host for greedy decode instead of 600KB+ logits!
#[cube(launch_unchecked)]
fn argmax_f32_kernel(logits: &[f32], out_idx: &mut [u32], len: u32) {
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let len_u = len as usize;

    let mut best_val = f32::new(-1.0e30_f32);
    let mut best_i = 0u32;
    let mut i = tid;
    while i < len_u {
        let v = logits[i];
        if v > best_val {
            best_val = v;
            best_i = i as u32;
        }
        i += cube_dim;
    }

    let mut sh_val = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE * 64usize);
    let mut sh_idx = Shared::<[u32]>::new_slice(MAX_PLANES_PER_CUBE * 64usize);
    sh_val[tid] = best_val;
    sh_idx[tid] = best_i;
    sync_cube();

    if tid == 0usize {
        let mut g_val = sh_val[0usize];
        let mut g_idx = sh_idx[0usize];
        for t in 1..cube_dim {
            if sh_val[t] > g_val {
                g_val = sh_val[t];
                g_idx = sh_idx[t];
            }
        }
        out_idx[0usize] = g_idx;
    }
}

/// Single-cube GPU argmax over `len` logits -> writes `[max_val_bits, offset + max_idx]`.
#[cube(launch_unchecked)]
fn argmax_f32_val_idx_kernel(logits: &[f32], out_pair: &mut [u32], len: u32, idx_offset: u32) {
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let len_u = len as usize;

    let mut best_val = f32::new(-1.0e30_f32);
    let mut best_i = 0u32;
    let mut i = tid;
    while i < len_u {
        let v = logits[i];
        if v > best_val {
            best_val = v;
            best_i = i as u32;
        }
        i += cube_dim;
    }

    let mut sh_val = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE * 64usize);
    let mut sh_idx = Shared::<[u32]>::new_slice(MAX_PLANES_PER_CUBE * 64usize);
    sh_val[tid] = best_val;
    sh_idx[tid] = best_i;
    sync_cube();

    if tid == 0usize {
        let mut g_val = sh_val[0usize];
        let mut g_idx = sh_idx[0usize];
        for t in 1..cube_dim {
            if sh_val[t] > g_val || (sh_val[t] == g_val && sh_idx[t] < g_idx) {
                g_val = sh_val[t];
                g_idx = sh_idx[t];
            }
        }
        out_pair[0usize] = u32::reinterpret(g_val);
        out_pair[1usize] = g_idx + idx_offset;
    }
}

/// Elementwise vector scale-accumulate: `dst[i] += weight * src[i]` (used for MoE expert combining).
#[cube(launch_unchecked)]
fn scale_add_f32_kernel(dst: &mut [f32], src: &[f32], weight: f32, len: u32) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (len as usize) {
        dst[idx] = dst[idx] + weight * src[idx];
    }
}

#[cube(launch_unchecked)]
fn zero_f32_kernel(dst: &mut [f32], len: u32) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (len as usize) {
        dst[idx] = 0.0f32;
    }
}

#[cube(launch_unchecked)]
fn copy_u32_range_kernel(src: &[u32], dst: &mut [u32], src_off: u32, dst_off: u32, len: u32) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (len as usize) {
        dst[(dst_off as usize) + idx] = src[(src_off as usize) + idx];
    }
}

pub fn argmax_f32(dev: &UmaDevice, logits: &GpuBuffer, out_idx: &GpuBuffer, len: usize) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        argmax_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(cube_dim),
            logits.as_arg(),
            out_idx.as_arg(),
            len as u32,
        );
    }
    dev.record_launch();
}

pub fn argmax_f32_val_idx(
    dev: &UmaDevice,
    logits: &GpuBuffer,
    out_pair: &GpuBuffer,
    len: usize,
    idx_offset: usize,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        argmax_f32_val_idx_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(cube_dim),
            logits.as_arg(),
            out_pair.as_arg(),
            len as u32,
            idx_offset as u32,
        );
    }
    dev.record_launch();
}

pub fn scale_add_f32(dev: &UmaDevice, dst: &GpuBuffer, src: &GpuBuffer, weight: f32, len: usize) {
    let cube_dim = 256u32;
    let cubes = (len as u32).div_ceil(cube_dim);
    unsafe {
        scale_add_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            dst.as_arg(),
            src.as_arg(),
            weight,
            len as u32,
        );
    }
    dev.record_launch();
}

pub fn zero_f32(dev: &UmaDevice, dst: &GpuBuffer, len: usize) {
    let cube_dim = 256u32;
    let cubes = (len as u32).div_ceil(cube_dim);
    unsafe {
        zero_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            dst.as_arg(),
            len as u32,
        );
    }
    dev.record_launch();
}

pub fn copy_u32_range(
    dev: &UmaDevice,
    src: &GpuBuffer,
    dst: &GpuBuffer,
    src_off: usize,
    dst_off: usize,
    len: usize,
) {
    if len == 0 {
        return;
    }
    let cube_dim = 256u32;
    let cubes = (len as u32).div_ceil(cube_dim);
    unsafe {
        copy_u32_range_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            src.as_arg(),
            dst.as_arg(),
            src_off as u32,
            dst_off as u32,
            len as u32,
        );
    }
    dev.record_launch();
}
