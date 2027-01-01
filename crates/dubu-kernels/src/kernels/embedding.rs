use cubecl::prelude::*;

use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};
use crate::kernels::q4k_scales::{
    q6k_soa_is_compact, unpack_q4k_compact_chunk, unpack_q6k_compact_sub,
};

#[cube(launch_unchecked)]
fn embedding_f32_kernel(
    table: &[f32],
    token_ids: &[u32],
    out: &mut [f32],
    hidden: u32,
    single_tok: u32,
    #[comptime] use_single_tok: bool,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let h = hidden as usize;
    let tok = if use_single_tok {
        single_tok as usize
    } else {
        token_ids[b] as usize
    };
    let src_off = tok * h;
    let dst_off = b * h;
    let mut c = tid;
    while c < h {
        out[dst_off + c] = table[src_off + c];
        c += stride;
    }
}

#[cube(launch_unchecked)]
fn embedding_f16_packed_kernel(
    table: &[u32],
    token_ids: &[u32],
    out: &mut [f32],
    hidden: u32,
    single_tok: u32,
    #[comptime] use_single_tok: bool,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let h = hidden as usize;
    let words = h / 2usize;
    let tok = if use_single_tok {
        single_tok as usize
    } else {
        token_ids[b] as usize
    };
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

#[cube]
#[allow(clippy::too_many_arguments)]
fn embedding_q8_0_soa_copy_row(
    qs: &[u32],
    scales: &[u32],
    out: &mut [f32],
    eff_tok: usize,
    dst_off: usize,
    tid: usize,
    stride: usize,
    words: usize,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
) {
    let src_q = eff_tok * (qs_row_stride_u32 as usize);
    let src_s = eff_tok * (scales_per_row_u32 as usize);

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
#[allow(clippy::too_many_arguments)]
fn embedding_q8_0_soa_kernel(
    qs: &[u32],
    scales: &[u32],
    token_ids: &[u32],
    out: &mut [f32],
    hidden: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    single_tok: u32,
    vocab_offset: u32,
    local_vocab: u32,
    #[comptime] use_single_tok: bool,
    #[comptime] is_sharded: bool,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let h = hidden as usize;
    let blocks = h / 32usize;
    let words = blocks * 8usize;
    let tok_u32 = if use_single_tok {
        single_tok
    } else {
        token_ids[b]
    };
    let dst_off = b * h;

    if comptime!(is_sharded) {
        if tok_u32 >= vocab_offset && tok_u32 < vocab_offset + local_vocab {
            let eff_tok = (tok_u32 - vocab_offset) as usize;
            embedding_q8_0_soa_copy_row(
                qs,
                scales,
                out,
                eff_tok,
                dst_off,
                tid,
                stride,
                words,
                qs_row_stride_u32,
                scales_per_row_u32,
            );
        } else {
            let mut c = tid;
            while c < h {
                out[dst_off + c] = 0.0f32;
                c += stride;
            }
        }
    } else {
        let eff_tok = tok_u32 as usize;
        embedding_q8_0_soa_copy_row(
            qs,
            scales,
            out,
            eff_tok,
            dst_off,
            tid,
            stride,
            words,
            qs_row_stride_u32,
            scales_per_row_u32,
        );
    }
}

#[cube(launch_unchecked)]
fn embedding_q4k_soa_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    token_ids: &[u32],
    out: &mut [f32],
    hidden: u32,
    single_tok: u32,
    #[comptime] use_single_tok: bool,
    #[comptime] compact: bool,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let h = hidden as usize;
    let blocks = h / 256usize;
    let words = blocks * 32usize;
    let tok = if use_single_tok {
        single_tok as usize
    } else {
        token_ids[b] as usize
    };
    let src_q = tok * words;
    let sm_stride = if compact { 5usize } else { 8usize };
    let src_sm = tok * blocks * sm_stride;
    let dst_off = b * h;

    let mut w = tid;
    while w < words {
        let blk = w / 32usize;
        let local_w = w % 32usize;
        let chunk = local_w / 8usize;
        let in_chunk = local_w % 8usize;

        let (d1, m1, d2, m2) = if compact {
            unpack_q4k_compact_chunk(scales_mins, src_sm + blk * 5usize, chunk)
        } else {
            let sm0 = scales_mins[src_sm + blk * 8usize + chunk * 2usize];
            let sm1 = scales_mins[src_sm + blk * 8usize + chunk * 2usize + 1usize];
            (
                unpack_f16_lo(sm0),
                unpack_f16_hi(sm0),
                unpack_f16_lo(sm1),
                unpack_f16_hi(sm1),
            )
        };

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
    dev: &Device,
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
            0u32,
            false,
        );
    }
    dev.record_launch();
}

pub fn embedding_f32_single(
    dev: &Device,
    table: &GpuBuffer,
    token_id: u32,
    out: &GpuBuffer,
    hidden: usize,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        embedding_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(cube_dim),
            table.as_arg(),
            out.as_arg(),
            out.as_arg(),
            hidden as u32,
            token_id,
            true,
        );
    }
    dev.record_launch();
}

pub fn embedding_f16_packed(
    dev: &Device,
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
            0u32,
            false,
        );
    }
    dev.record_launch();
}

pub fn embedding_f16_packed_single(
    dev: &Device,
    table: &GpuBuffer,
    token_id: u32,
    out: &GpuBuffer,
    hidden: usize,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        embedding_f16_packed_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(cube_dim),
            table.as_arg(),
            out.as_arg(),
            out.as_arg(),
            hidden as u32,
            token_id,
            true,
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
    single_tok: u32,
    #[comptime] use_single_tok: bool,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let cols_u = cols as usize;
    let half_cols = cols_u / 2usize;
    let tok = if use_single_tok {
        single_tok
    } else {
        token_ids[b]
    };
    let dst_off = b * cols_u;

    if tok >= vocab_offset && tok < vocab_offset + local_vocab {
        let local_id = (tok - vocab_offset) as usize;
        let src_off = local_id * half_cols;
        let mut p = tid;
        while p < half_cols {
            let word = table[src_off + p];
            out[dst_off + p * 2usize] = crate::kernels::quant::unpack_bf16_lo(word);
            out[dst_off + p * 2usize + 1usize] = crate::kernels::quant::unpack_bf16_hi(word);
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
    dev: &Device,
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
            0u32,
            false,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn embedding_bf16_sharded_single(
    dev: &Device,
    table: &GpuBuffer,
    token_id: u32,
    out: &GpuBuffer,
    hidden: usize,
    vocab_offset: usize,
    local_vocab: usize,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        embedding_bf16_sharded_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(cube_dim),
            table.as_arg(),
            out.as_arg(),
            out.as_arg(),
            hidden as u32,
            vocab_offset as u32,
            local_vocab as u32,
            token_id,
            true,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn embedding_q8_0_soa_strided(
    dev: &Device,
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
            0u32,
            0u32,
            0u32,
            false,
            false,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn embedding_q8_0_soa_sharded(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    token_ids: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    hidden: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    vocab_offset: usize,
    local_vocab: usize,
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
            0u32,
            vocab_offset as u32,
            local_vocab as u32,
            false,
            true,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn embedding_q8_0_soa_sharded_single(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    token_id: u32,
    out: &GpuBuffer,
    hidden: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    vocab_offset: usize,
    local_vocab: usize,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        embedding_q8_0_soa_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_arg(),
            scales.as_arg(),
            out.as_arg(),
            out.as_arg(),
            hidden as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            token_id,
            vocab_offset as u32,
            local_vocab as u32,
            true,
            true,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn embedding_q8_0_soa_strided_single(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    token_id: u32,
    out: &GpuBuffer,
    hidden: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        embedding_q8_0_soa_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_arg(),
            scales.as_arg(),
            out.as_arg(),
            out.as_arg(),
            hidden as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            token_id,
            0u32,
            0u32,
            true,
            false,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn embedding_q8_0_soa(
    dev: &Device,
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
    dev: &Device,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    token_ids: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    hidden: usize,
    compact: bool,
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
            0u32,
            false,
            compact,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn embedding_q5k_soa_kernel(
    qs: &[u32],
    qh: &[u32],
    scales_mins: &[u32],
    token_ids: &[u32],
    out: &mut [f32],
    hidden: u32,
    single_tok: u32,
    #[comptime] use_single_tok: bool,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let h = hidden as usize;
    let blocks = h / 256usize;
    let n_sub = blocks * 8usize;
    let words = blocks * 32usize;
    let tok = if use_single_tok {
        single_tok as usize
    } else {
        token_ids[b] as usize
    };
    let src_q = tok * words;
    let src_sub = tok * n_sub;
    let dst_off = b * h;

    let mut w = tid;
    while w < words {
        let sub = w / 4usize;
        let wi = w % 4usize;
        let sm = scales_mins[src_sub + sub];
        let d = unpack_f16_lo(sm);
        let m = unpack_f16_hi(sm);
        let qh_w = qh[src_sub + sub];
        let qs_w = qs[src_q + w];
        let k_base = dst_off + sub * 32usize + wi * 8usize;
        #[unroll]
        for ni in 0..8usize {
            let e = wi * 8usize + ni;
            let qv = ((qs_w >> ((ni * 4usize) as u32)) & 0x0Fu32)
                | (((qh_w >> (e as u32)) & 1u32) << 4u32);
            out[k_base + ni] = d * f32::cast_from(qv) - m;
        }
        w += stride;
    }
}

#[cube(launch_unchecked)]
fn embedding_q6k_soa_kernel(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
    token_ids: &[u32],
    out: &mut [f32],
    hidden: u32,
    single_tok: u32,
    #[comptime] use_single_tok: bool,
    #[comptime] compact: bool,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let h = hidden as usize;
    let blocks = h / 256usize;
    let n_sub = blocks * 16usize;
    let words = blocks * 32usize;
    let tok = if use_single_tok {
        single_tok as usize
    } else {
        token_ids[b] as usize
    };
    let src_ql = tok * words;
    let src_qh = tok * n_sub;
    let sc_stride = if compact { 5usize } else { 8usize };
    let src_sc = tok * (blocks * sc_stride);
    let dst_off = b * h;

    let mut w = tid;
    while w < words {
        let sub = w / 2usize;
        let wi = w % 2usize;
        let d = if compact {
            unpack_q6k_compact_sub(scales, src_sc + (sub / 16usize) * 5usize, sub % 16usize)
        } else {
            let sc_w = scales[src_sc + sub / 2usize];
            select(
                (sub % 2usize) == 0usize,
                unpack_f16_lo(sc_w),
                unpack_f16_hi(sc_w),
            )
        };
        let qh_w = qh[src_qh + sub];
        let ql_w = ql[src_ql + w];
        let k_base = dst_off + sub * 16usize + wi * 8usize;
        #[unroll]
        for ni in 0..8usize {
            let e = wi * 8usize + ni;
            let qv = ((ql_w >> ((ni * 4usize) as u32)) & 0x0Fu32)
                | (((qh_w >> ((e * 2usize) as u32)) & 3u32) << 4u32);
            out[k_base + ni] = d * (f32::cast_from(qv) - 32.0f32);
        }
        w += stride;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn embedding_q5k_soa(
    dev: &Device,
    qs: &GpuBuffer,
    qh: &GpuBuffer,
    scales_mins: &GpuBuffer,
    token_ids: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    hidden: usize,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        embedding_q5k_soa_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_arg(),
            qh.as_arg(),
            scales_mins.as_arg(),
            token_ids.as_arg(),
            out.as_arg(),
            hidden as u32,
            0u32,
            false,
        );
    }
    dev.record_launch();
}

pub fn embedding_q5k_soa_single(
    dev: &Device,
    qs: &GpuBuffer,
    qh: &GpuBuffer,
    scales_mins: &GpuBuffer,
    token_id: u32,
    out: &GpuBuffer,
    hidden: usize,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        embedding_q5k_soa_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_arg(),
            qh.as_arg(),
            scales_mins.as_arg(),
            out.as_arg(),
            out.as_arg(),
            hidden as u32,
            token_id,
            true,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn embedding_q6k_soa(
    dev: &Device,
    ql: &GpuBuffer,
    qh: &GpuBuffer,
    scales: &GpuBuffer,
    token_ids: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    hidden: usize,
) {
    let rows = ql.len / ((hidden / 256).max(1) * 32);
    let compact = q6k_soa_is_compact(scales.len, rows, hidden);
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        embedding_q6k_soa_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            ql.as_arg(),
            qh.as_arg(),
            scales.as_arg(),
            token_ids.as_arg(),
            out.as_arg(),
            hidden as u32,
            0u32,
            false,
            compact,
        );
    }
    dev.record_launch();
}

pub fn embedding_q6k_soa_single(
    dev: &Device,
    ql: &GpuBuffer,
    qh: &GpuBuffer,
    scales: &GpuBuffer,
    token_id: u32,
    out: &GpuBuffer,
    hidden: usize,
) {
    let rows = ql.len / ((hidden / 256).max(1) * 32);
    let compact = q6k_soa_is_compact(scales.len, rows, hidden);
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        embedding_q6k_soa_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(cube_dim),
            ql.as_arg(),
            qh.as_arg(),
            scales.as_arg(),
            out.as_arg(),
            out.as_arg(),
            hidden as u32,
            token_id,
            true,
            compact,
        );
    }
    dev.record_launch();
}

pub fn embedding_q4k_soa_single(
    dev: &Device,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    token_id: u32,
    out: &GpuBuffer,
    hidden: usize,
    compact: bool,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        embedding_q4k_soa_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_arg(),
            scales_mins.as_arg(),
            out.as_arg(),
            out.as_arg(),
            hidden as u32,
            token_id,
            true,
            compact,
        );
    }
    dev.record_launch();
}
