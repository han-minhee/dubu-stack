use crate::kernels::backend::Device;
use cubecl::prelude::*;

mod f32_f16;
mod kquants;
mod q4_0;
mod q8_0_f16s;
mod q8_0_q8_1_base;
mod q8_0_q8_1_fused;

pub use f32_f16::batched_head_gemv_f32;
pub use f32_f16::gemv_bf16_packed;
pub use f32_f16::gemv_f16_packed;
pub use f32_f16::gemv_f32;
pub use f32_f16::gemv_f32_splitk;
pub use kquants::gemv_q4k_direct;
pub use kquants::gemv_q4k_direct_q8_1_b1;
pub use kquants::gemv_q4k_direct_q8_1_sums_b1;
pub use kquants::gemv_q4k_soa;
pub use kquants::gemv_q4k_soa_dual;
pub use kquants::gemv_q4k_soa_gate_up_geglu;
pub use kquants::gemv_q4k_soa_gate_up_geglu_b1;
pub use kquants::gemv_q4k_soa_gate_up_swiglu;
pub use kquants::gemv_q4k_soa_gate_up_swiglu_b1;
pub use kquants::gemv_q4k_soa_q8_1_b1;
pub use kquants::gemv_q4k_soa_q8_1_gate_up_geglu_b1;
pub use kquants::gemv_q4k_soa_q8_1_gate_up_geglu_q8_1_b1;
pub use kquants::gemv_q4k_soa_row_pair;
pub use kquants::gemv_q5k_soa;
pub use kquants::gemv_q5k_soa_q8_1_b1;
pub use kquants::gemv_q5k_soa_q8_1_sums_b1;
pub use kquants::gemv_q6k_direct;
pub use kquants::gemv_q6k_direct_q8_1_b1;
pub use kquants::gemv_q6k_soa;
pub use kquants::gemv_q6k_soa_q8_1_b1;
pub use q4_0::gemv_q4_0_soa;
pub use q4_0::gemv_q4_0_soa_gate_up_geglu_b1;
pub use q4_0::gemv_q4_0_soa_ple_gate_mul_b1;
pub use q8_0_f16s::batched_head_gemv_q8_0;
pub use q8_0_f16s::gemv_q8_0_loop_blend_b1;
pub use q8_0_f16s::gemv_q8_0_soa;
pub use q8_0_f16s::gemv_q8_0_soa_f16s_b1_with_rpp;
pub use q8_0_f16s::gemv_q8_0_soa_gate_up_geglu_b1;
pub use q8_0_f16s::gemv_q8_0_soa_gate_up_geglu_b1_strided;
pub use q8_0_f16s::gemv_q8_0_soa_strided;
pub use q8_0_q8_1_base::gemv_q8_0_q8_1_b1;
pub use q8_0_q8_1_base::gemv_q8_0_q8_1_b1_with_rpp;
pub use q8_0_q8_1_base::gemv_q8_0_q8_1_small_batch;
pub(crate) use q8_0_q8_1_base::q8_0_q8_1_vec4_dot_acc;
pub use q8_0_q8_1_base::quantize_f32_to_q8_1;
pub use q8_0_q8_1_fused::gemv_q8_0_q8_1_gate_up_geglu_b1;
pub use q8_0_q8_1_fused::gemv_q8_0_q8_1_gate_up_geglu_fwht_q8_1_blocksum_b1;
pub use q8_0_q8_1_fused::gemv_q8_0_q8_1_gate_up_geglu_q8_1_b1;
pub use q8_0_q8_1_fused::gemv_q8_0_q8_1_gate_up_geglu_q8_1_small_batch;
pub use q8_0_q8_1_fused::gemv_q8_0_q8_1_gate_up_swiglu_fwht_q8_1_blocksum_b1;
pub use q8_0_q8_1_fused::gemv_q8_0_q8_1_gate_up_swiglu_q8_1_b1;
pub use q8_0_q8_1_fused::gemv_q8_0_q8_1_hc_down_inject_q8_1_b1;
pub use q8_0_q8_1_fused::gemv_q8_0_q8_1_hc_up_collapse_q8_1_b1;
pub use q8_0_q8_1_fused::gemv_q8_0_q8_1_hc_up_collapse_q8_1_fwht_b1;
pub use q8_0_q8_1_fused::gemv_q8_0_q8_1_hc_up_collapse_q8_1_fwht_blocksum_b1;
pub use q8_0_q8_1_fused::gemv_q8_0_soa_gate_up_swiglu_oai_b1;

/// Branchless IEEE-754 magic-constant `u4 -> f32` conversion (`8388608.0 + nib - 8388608.0`).
#[cube]
fn u4_to_f32_magic(nib: u32) -> f32 {
    f32::reinterpret(0x4B00_0000u32 | (nib & 0x0Fu32)) - 8388608.0f32
}

#[cube(launch_unchecked)]
fn reduce_ksplit_kernel(
    partial: &[f32],
    out: &mut [f32],
    rows: u32,
    #[comptime] batch: u32,
    #[comptime] ksplit: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let rows_u = rows as usize;
    let total = (batch as usize) * rows_u;
    if idx < total {
        let b = idx / rows_u;
        let r = idx % rows_u;
        let mut sum = 0.0f32;
        #[unroll]
        for k in 0..(ksplit as usize) {
            sum += partial[(b * (ksplit as usize) + k) * rows_u + r];
        }
        out[idx] = sum;
    }
}

/// Helper to read an unaligned `u16` at byte offset `byte_off` from a `u32` buffer.
#[cube]
fn read_u16_byte_offset(buf: &[u32], byte_off: usize) -> u32 {
    let word_idx = byte_off / 4usize;
    let shift = ((byte_off % 4usize) * 8usize) as u32;
    let w0 = buf[word_idx];
    if (byte_off % 4usize) <= 2usize {
        (w0 >> shift) & 0xFFFFu32
    } else {
        let w1 = buf[word_idx + 1usize];
        ((w0 >> 24u32) | (w1 << 8u32)) & 0xFFFFu32
    }
}

/// Helper to read a single `u8` at byte offset `byte_off` from a `u32` buffer.
#[cube]
fn read_u8_byte_offset(buf: &[u32], byte_off: usize) -> u32 {
    let word_idx = byte_off / 4usize;
    let shift = ((byte_off % 4usize) * 8usize) as u32;
    (buf[word_idx] >> shift) & 0xFFu32
}

fn gemv_grid_rows_per_plane(
    dev: &Device,
    rows: usize,
    desired_cube_dim: u32,
    rows_per_plane: u32,
) -> (u32, u32, u32) {
    let cube_dim = dev.cube_dim_1d(desired_cube_dim);
    let plane_dim = dev.profile.plane_dim.max(1);
    let planes_per_cube = (cube_dim / plane_dim).max(1);
    let rows_per_cube = planes_per_cube * rows_per_plane;
    let total_cubes = (rows as u32).div_ceil(rows_per_cube).max(1);
    let cubes_y = total_cubes.div_ceil(65535).max(1);
    let cubes_x = total_cubes.div_ceil(cubes_y).min(65535).max(1);
    (cube_dim, cubes_x, cubes_y)
}

fn gemv_grid(dev: &Device, rows: usize) -> (u32, u32, u32) {
    gemv_grid_rows_per_plane(dev, rows, 256, 1)
}

pub(crate) const MAX_GEMV_BATCH: usize = 8;
