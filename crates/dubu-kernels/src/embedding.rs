use cubecl::prelude::*;

use crate::backend::{GpuBuffer, UmaDevice};
use crate::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};

#[cube(launch_unchecked)]
fn embedding_f32_kernel(table: &[f32], token_ids: &[u32], out: &mut [f32], hidden: u32) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let h = hidden as usize;
    let tok = token_ids[b] as usize;
    let src_off = tok * h;
    let dst_off = b * h;
    let mut c = tid;
    while c < h {
        out[dst_off + c] = table[src_off + c];
        c += stride;
    }
}

#[cube(launch_unchecked)]
fn embedding_f16_packed_kernel(table: &[u32], token_ids: &[u32], out: &mut [f32], hidden: u32) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let h = hidden as usize;
    let words = h / 2usize;
    let tok = token_ids[b] as usize;
    let src_off = tok * words;
    let dst_off = b * h;
    let mut w = tid;
    while w < words {
        let word = table[src_off + w];
        out[dst_off + w * 2usize] = unpack_f16_lo(word);
        out[dst_off + w * 2usize + 1usize] = unpack_f16_hi(word);
        w += stride;
    }
}

#[cube(launch_unchecked)]
fn embedding_q8_0_soa_kernel(
    qs: &[u32],
    scales: &[u32],
    token_ids: &[u32],
    out: &mut [f32],
    hidden: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let h = hidden as usize;
    let blocks = h / 32usize;
    let words = blocks * 8usize;
    let tok = token_ids[b] as usize;
    let src_q = tok * (qs_row_stride_u32 as usize);
    let src_s = tok * (scales_per_row_u32 as usize);
    let dst_off = b * h;

    let mut w = tid;
    while w < words {
        let blk = w / 8usize;
        let local_w = w % 8usize;
        let s_word = scales[src_s + blk / 2usize];
        let d = select(
            (blk % 2usize) == 0usize,
            unpack_f16_lo(s_word),
            unpack_f16_hi(s_word),
        );
        let q_word = qs[src_q + w];
        let k_base = dst_off + blk * 32usize + local_w * 4usize;
        #[unroll]
        for bi in 0..4usize {
            let q = sign_extend_i8(q_word >> ((bi * 8usize) as u32));
            out[k_base + bi] = d * q;
        }
        w += stride;
    }
}

#[cube(launch_unchecked)]
fn embedding_q4k_soa_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    token_ids: &[u32],
    out: &mut [f32],
    hidden: u32,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let h = hidden as usize;
    let blocks = h / 256usize;
    let words = blocks * 32usize;
    let tok = token_ids[b] as usize;
    let src_q = tok * words;
    let src_sm = tok * blocks * 8usize;
    let dst_off = b * h;

    let mut w = tid;
    while w < words {
        let blk = w / 32usize;
        let local_w = w % 32usize;
        let chunk = local_w / 8usize;
        let in_chunk = local_w % 8usize;

        let sm0 = scales_mins[src_sm + blk * 8usize + chunk * 2usize];
        let sm1 = scales_mins[src_sm + blk * 8usize + chunk * 2usize + 1usize];
        let d1 = unpack_f16_lo(sm0);
        let m1 = unpack_f16_hi(sm0);
        let d2 = unpack_f16_lo(sm1);
        let m2 = unpack_f16_hi(sm1);

        let q_word = qs[src_q + w];
        let k_base = dst_off + blk * 256usize + chunk * 64usize + in_chunk * 4usize;
        #[unroll]
        for bi in 0..4usize {
            let byte = (q_word >> ((bi * 8usize) as u32)) & 0xFFu32;
            out[k_base + bi] = d1 * f32::cast_from(byte & 0x0Fu32) - m1;
            out[k_base + bi + 32usize] = d2 * f32::cast_from(byte >> 4u32) - m2;
        }
        w += stride;
    }
}

pub fn embedding_f32(
    dev: &UmaDevice,
    table: &GpuBuffer,
    token_ids: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    hidden: usize,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        embedding_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            table.as_arg(),
            token_ids.as_arg(),
            out.as_arg(),
            hidden as u32,
        );
    }
    dev.record_launch();
}

pub fn embedding_f16_packed(
    dev: &UmaDevice,
    table: &GpuBuffer,
    token_ids: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    hidden: usize,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        embedding_f16_packed_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            table.as_arg(),
            token_ids.as_arg(),
            out.as_arg(),
            hidden as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn embedding_bf16_sharded_kernel(
    table: &[u32],
    token_ids: &[u32],
    out: &mut [f32],
    cols: u32,
    vocab_offset: u32,
    local_vocab: u32,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let cols_u = cols as usize;
    let half_cols = cols_u / 2usize;
    let tok = token_ids[b];
    let dst_off = b * cols_u;

    if tok >= vocab_offset && tok < vocab_offset + local_vocab {
        let local_id = (tok - vocab_offset) as usize;
        let src_off = local_id * half_cols;
        let mut p = tid;
        while p < half_cols {
            let word = table[src_off + p];
            out[dst_off + p * 2usize] = crate::uma_quant_kernels::unpack_bf16_lo(word);
            out[dst_off + p * 2usize + 1usize] = crate::uma_quant_kernels::unpack_bf16_hi(word);
            p += cdim;
        }
    } else {
        let mut c = tid;
        while c < cols_u {
            out[dst_off + c] = 0.0f32;
            c += cdim;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn embedding_bf16_sharded(
    dev: &UmaDevice,
    table: &GpuBuffer,
    token_ids: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    hidden: usize,
    vocab_offset: usize,
    local_vocab: usize,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        embedding_bf16_sharded_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            table.as_arg(),
            token_ids.as_arg(),
            out.as_arg(),
            hidden as u32,
            vocab_offset as u32,
            local_vocab as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn embedding_q8_0_soa_strided(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    token_ids: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    hidden: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        embedding_q8_0_soa_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_arg(),
            scales.as_arg(),
            token_ids.as_arg(),
            out.as_arg(),
            hidden as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn embedding_q8_0_soa(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    token_ids: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    hidden: usize,
    scales_per_row_u32: usize,
) {
    embedding_q8_0_soa_strided(
        dev,
        qs,
        scales,
        token_ids,
        out,
        batch,
        hidden,
        hidden / 4,
        scales_per_row_u32,
    );
}

pub fn embedding_q4k_soa(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    token_ids: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    hidden: usize,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        embedding_q4k_soa_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_arg(),
            scales_mins.as_arg(),
            token_ids.as_arg(),
            out.as_arg(),
            hidden as u32,
        );
    }
    dev.record_launch();
}
