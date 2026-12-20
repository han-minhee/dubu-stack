#![allow(
    clippy::too_many_arguments,
    clippy::assign_op_pattern,
    clippy::unnecessary_cast
)]

pub mod deepseek41;
pub mod ernie55;
pub mod gemma4;
pub mod hy4_flash;
pub mod inkling2;
pub mod minimax_m3;
pub mod muse_glimmer;
pub mod nemochonk;
pub mod offload_table;
pub mod qwen4;
#[cfg(test)]
mod tests;

pub use offload_table::{HostEmbeddingTable, RowPrefetchHandle};

use cubecl::prelude::*;
use dubu_core::DType;
use dubu_dist::{CommBackend, WireDType};
use dubu_gguf::GgufFile;
use dubu_kernels::{GpuBuffer, UmaDevice, activation, moe, sampling, uma_quant_kernels};
use half::{bf16, f16};
use rayon::prelude::*;

use crate::config::{FfnActivation, ModelConfig, ModelError, Result};
use crate::scratch::{ExecutionScratch, WeightMatrix};
use crate::weights::{
    ExpertWeights, LoadOptions, prepare_raw_slice, read_f32_vector, upload_matrix,
};
pub use dubu_kernels::indexer::select_top_k_indices as indexer_top_k;

#[cube(launch_unchecked)]
fn add_into_kernel(a: &[f32], b: &[f32], out: &mut [f32], len: u32) {
    let i = ABSOLUTE_POS as usize;
    if i < (len as usize) {
        out[i] = a[i] + b[i];
    }
}

#[cube(launch_unchecked)]
fn add_inplace_kernel(dst: &mut [f32], src: &[f32], len: u32) {
    let i = ABSOLUTE_POS as usize;
    if i < (len as usize) {
        dst[i] = dst[i] + src[i];
    }
}

#[cube(launch_unchecked)]
fn copy_slice_kernel(src: &[f32], dst: &mut [f32], src_off: u32, dst_off: u32, len: u32) {
    let i = ABSOLUTE_POS as usize;
    if i < (len as usize) {
        dst[(dst_off as usize) + i] = src[(src_off as usize) + i];
    }
}

#[cube(launch_unchecked)]
fn mul_elem_kernel(a: &[f32], b: &[f32], out: &mut [f32], len: u32) {
    let i = ABSOLUTE_POS as usize;
    if i < (len as usize) {
        out[i] = a[i] * b[i];
    }
}

#[cube(launch_unchecked)]
fn add_bias_kernel(buf: &mut [f32], bias: &[f32], batch: u32, cols: u32) {
    let i = ABSOLUTE_POS as usize;
    let cols_u = cols as usize;
    if i < (batch as usize) * cols_u {
        buf[i] = buf[i] + bias[i % cols_u];
    }
}

pub fn add_into(dev: &UmaDevice, a: &GpuBuffer, b: &GpuBuffer, out: &GpuBuffer, len: usize) {
    let cubes = (len as u32).div_ceil(256);
    unsafe {
        add_into_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            a.as_arg(),
            b.as_arg(),
            out.as_arg(),
            len as u32,
        );
    }
    dev.record_launch();
}

pub fn add_inplace(dev: &UmaDevice, dst: &GpuBuffer, src: &GpuBuffer, len: usize) {
    let cubes = (len as u32).div_ceil(256);
    unsafe {
        add_inplace_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            dst.as_arg(),
            src.as_arg(),
            len as u32,
        );
    }
    dev.record_launch();
}

pub fn copy_slice(
    dev: &UmaDevice,
    src: &GpuBuffer,
    dst: &GpuBuffer,
    src_off: usize,
    dst_off: usize,
    len: usize,
) {
    let cubes = (len as u32).div_ceil(256);
    unsafe {
        copy_slice_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            src.as_arg(),
            dst.as_arg(),
            src_off as u32,
            dst_off as u32,
            len as u32,
        );
    }
    dev.record_launch();
}

pub fn mul_elem(dev: &UmaDevice, a: &GpuBuffer, b: &GpuBuffer, out: &GpuBuffer, len: usize) {
    let cubes = (len as u32).div_ceil(256);
    unsafe {
        mul_elem_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            a.as_arg(),
            b.as_arg(),
            out.as_arg(),
            len as u32,
        );
    }
    dev.record_launch();
}

pub fn add_bias(dev: &UmaDevice, buf: &GpuBuffer, bias: &GpuBuffer, batch: usize, cols: usize) {
    let cubes = ((batch * cols) as u32).div_ceil(256);
    unsafe {
        add_bias_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            buf.as_arg(),
            bias.as_arg(),
            batch as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}

/// Execute a single `WeightMatrix` multiply using Q8_1 block-sum dp4a when aligned, growing scratch
/// Q8_1 buffers if needed.
#[inline]
pub(crate) fn linear_blocksum(
    dev: &UmaDevice,
    scratch: &mut ExecutionScratch,
    mat: &WeightMatrix,
    inp: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
) {
    scratch.ensure_x_q8_1(dev, batch, mat.cols());
    mat.linear_with_q8_1_blocksum(
        dev,
        inp,
        out,
        &scratch.partial_scratch,
        &scratch.x_q8_qs,
        &scratch.x_q8_scales,
        &scratch.x_q8_sums,
        batch,
    );
}

#[inline]
pub(crate) fn can_reuse_x_blocksum(prev: &WeightMatrix, cur: &WeightMatrix, batch: usize) -> bool {
    prev.cols() == cur.cols()
        && !matches!(prev, WeightMatrix::RowChunked { .. })
        && !matches!(cur, WeightMatrix::RowChunked { .. })
        && prev.rows() >= 64
        && cur.rows() >= 64
        && prev.dtype() == cur.dtype()
        && prev.expects_fwht_input() == cur.expects_fwht_input()
        && (batch == 1 || !cur.expects_fwht_input())
}

/// Run a group of projections sharing the same input tensor, quantizing `inp` to Q8_1 (and running
/// FWHT at most once for `batch > 1`) when compatible across projections.
pub(crate) fn linear_normed_group(
    dev: &UmaDevice,
    scratch: &mut ExecutionScratch,
    inp: &GpuBuffer,
    batch: usize,
    cols: usize,
    proj: &[(&WeightMatrix, &GpuBuffer)],
) {
    if proj.is_empty() {
        return;
    }
    scratch.ensure_x_q8_1(dev, batch, cols);
    if batch > 1
        && cols.is_multiple_of(32)
        && proj.iter().filter(|(m, _)| m.expects_fwht_input()).count() > 1
    {
        scratch.ensure_mm_normed_fwht(dev, batch * cols);
        uma_quant_kernels::fwht_rows_block32(dev, inp, &scratch.mm_normed_fwht, batch * cols);
        let mut prev_plain: Option<&WeightMatrix> = None;
        for &(mat, out) in proj {
            if mat.expects_fwht_input() {
                mat.linear_pre_fwht(
                    dev,
                    &scratch.mm_normed_fwht,
                    out,
                    &scratch.partial_scratch,
                    batch,
                );
            } else if prev_plain.is_some_and(|p| can_reuse_x_blocksum(p, mat, batch)) {
                mat.linear_with_q8_1_reuse_x_blocksum(
                    dev,
                    inp,
                    out,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
            } else {
                mat.linear_with_q8_1_blocksum(
                    dev,
                    inp,
                    out,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
                prev_plain = Some(mat);
            }
        }
        return;
    }

    let mut prev: Option<&WeightMatrix> = None;
    for &(mat, out) in proj {
        if prev.is_some_and(|p| can_reuse_x_blocksum(p, mat, batch)) {
            mat.linear_with_q8_1_reuse_x_blocksum(
                dev,
                inp,
                out,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                batch,
            );
        } else {
            mat.linear_with_q8_1_blocksum(
                dev,
                inp,
                out,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                batch,
            );
            prev = Some(mat);
        }
    }
}

/// Like `linear_normed_group`, but reuses pre-computed `FWHT_32 + Q8_1_BlockSum` activations in
/// `scratch.x_q8_{qs,scales,sums}` for `batch == 1` FWHT-compatible projections. Non-FWHT
/// projections use `_alt` Q8_1 scratch buffers so the pre-computed FWHT buffers remain valid.
pub(crate) fn linear_normed_group_prequant_fwht(
    dev: &UmaDevice,
    scratch: &mut ExecutionScratch,
    inp: &GpuBuffer,
    batch: usize,
    cols: usize,
    fwht_q8_ready: bool,
    proj: &[(&WeightMatrix, &GpuBuffer)],
) {
    if batch == 1 && fwht_q8_ready && cols.is_multiple_of(32) {
        for &(mat, out) in proj {
            if mat.supports_fwht_q8_1_dp4a(dev)
                && mat.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    out,
                )
            {
                continue;
            }
            mat.linear_with_q8_1_blocksum(
                dev,
                inp,
                out,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                1,
            );
        }
        return;
    }
    linear_normed_group(dev, scratch, inp, batch, cols, proj);
}

// ---------- Zero-Drain GPU Tensor Utility Kernels (UMA iGPU Optimization) ----------

#[cube(launch_unchecked)]
fn split_interleaved_q_gate_kernel(
    q_full: &[f32],
    q_out: &mut [f32],
    gate_out: &mut [f32],
    total: u32,
    head_dim: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let hd = head_dim as usize;
    if idx < (total as usize) {
        let bh = idx / hd;
        let d = idx % hd;
        let src_base = bh * 2usize * hd;
        q_out[idx] = q_full[src_base + d];
        gate_out[idx] = q_full[src_base + hd + d];
    }
}

#[cube(launch_unchecked)]
fn split_deltanet_qkv_kernel(
    conv_out: &[f32],
    q_out: &mut [f32],
    k_out: &mut [f32],
    v_out: &mut [f32],
    batch: u32,
    k_dim: u32,
    v_dim: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let kd = k_dim as usize;
    let vd = v_dim as usize;
    let conv_ch = 2usize * kd + vd;
    if idx < (batch as usize) * conv_ch {
        let t = idx / conv_ch;
        let c = idx % conv_ch;
        let val = conv_out[idx];
        if c < kd {
            q_out[t * kd + c] = val;
        } else if c < 2usize * kd {
            k_out[t * kd + (c - kd)] = val;
        } else {
            v_out[t * vd + (c - 2usize * kd)] = val;
        }
    }
}

#[cube(launch_unchecked)]
fn signed_sqrt_dot_gate_kernel(
    x_norm: &[f32],
    k_norm: &[f32],
    w_opt: &[f32],
    value: &[f32],
    dst: &mut [f32],
    hc: u32,
    hidden: u32,
    #[comptime] has_w: bool,
    #[comptime] add_to_dst: bool,
) {
    let t = CUBE_POS_X as usize;
    let s = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let h_u = hidden as usize;
    let hc_u = hc as usize;
    let off = (t * hc_u + s) * h_u;

    let mut local_dot = 0.0f32;
    let mut d = tid;
    while d < h_u {
        let p = x_norm[off + d] * k_norm[off + d];
        let term = if has_w { p * w_opt[s * h_u + d] } else { p };
        local_dot += term;
        d += cdim;
    }

    let p_sum = plane_sum(local_dot);
    let mut sh = Shared::<[f32]>::new_slice(32usize);
    if UNIT_POS_PLANE == 0u32 {
        sh[PLANE_POS as usize] = p_sum;
    }
    sync_cube();
    let n_planes = cdim / (PLANE_DIM as usize);
    let mut dot = 0.0f32;
    for p in 0..n_planes {
        dot += sh[p];
    }
    dot = dot / f32::sqrt(f32::cast_from(hidden));
    let mag = f32::sqrt(f32::max(f32::abs(dot), 1.0e-6_f32));
    let signed_mag = select(dot < 0.0f32, -mag, mag);
    let gate = 1.0f32 / (1.0f32 + f32::exp(-signed_mag));

    let v_base = t * h_u;
    let mut d2 = tid;
    while d2 < h_u {
        let gv = value[v_base + d2] * gate;
        dst[off + d2] = if add_to_dst { dst[off + d2] + gv } else { gv };
        d2 += cdim;
    }
}

#[cube(launch_unchecked)]
fn mul_broadcast_row_kernel(buf: &mut [f32], vec: &[f32], batch: u32, cols: u32) {
    let idx = ABSOLUTE_POS as usize;
    let c_u = cols as usize;
    if idx < (batch as usize) * c_u {
        buf[idx] = buf[idx] * vec[idx % c_u];
    }
}

#[cube(launch_unchecked)]
fn scale_rows_by_vec_kernel(buf: &mut [f32], scales: &[f32], batch: u32, row_elems: u32) {
    let idx = ABSOLUTE_POS as usize;
    let re = row_elems as usize;
    if idx < (batch as usize) * re {
        buf[idx] = buf[idx] * scales[idx / re];
    }
}

#[cube(launch_unchecked)]
fn interleave_pair_kernel(a: &[f32], b: &[f32], dst: &mut [f32], batch: u32, cols: u32) {
    let idx = ABSOLUTE_POS as usize;
    let c_u = cols as usize;
    let c2 = c_u * 2usize;
    if idx < (batch as usize) * c2 {
        let t = idx / c2;
        let rem = idx % c2;
        dst[idx] = if rem < c_u {
            a[t * c_u + rem]
        } else {
            b[t * c_u + (rem - c_u)]
        };
    }
}

#[cube(launch_unchecked)]
fn strided_cols_kernel(
    buf_a: &[f32],
    buf_b: &mut [f32],
    batch: u32,
    wide_cols: u32,
    col_off: u32,
    slice_cols: u32,
    #[comptime] scatter: bool,
) {
    let idx = ABSOLUTE_POS as usize;
    let sc = slice_cols as usize;
    let wc = wide_cols as usize;
    let co = col_off as usize;
    if idx < (batch as usize) * sc {
        let t = idx / sc;
        let c = idx % sc;
        if scatter {
            buf_b[t * wc + co + c] = buf_a[idx];
        } else {
            buf_b[idx] = buf_a[t * wc + co + c];
        }
    }
}

#[cube(launch_unchecked)]
fn mean_cols_kernel(src: &[f32], dst: &mut [f32], batch: u32, cols: u32) {
    let t = ABSOLUTE_POS as usize;
    let c_u = cols as usize;
    if t < (batch as usize) {
        let mut s = 0.0f32;
        for c in 0..c_u {
            s += src[t * c_u + c];
        }
        dst[t] = s / f32::cast_from(cols);
    }
}

pub fn split_interleaved_q_gate(
    dev: &UmaDevice,
    q_full: &GpuBuffer,
    q_out: &GpuBuffer,
    gate_out: &GpuBuffer,
    total_elems: usize,
    head_dim: usize,
) {
    let cubes = (total_elems as u32).div_ceil(256);
    unsafe {
        split_interleaved_q_gate_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            q_full.as_arg(),
            q_out.as_arg(),
            gate_out.as_arg(),
            total_elems as u32,
            head_dim as u32,
        );
    }
    dev.record_launch();
}

pub fn split_deltanet_qkv(
    dev: &UmaDevice,
    conv_out: &GpuBuffer,
    q_out: &GpuBuffer,
    k_out: &GpuBuffer,
    v_out: &GpuBuffer,
    batch: usize,
    k_dim: usize,
    v_dim: usize,
) {
    let total = batch * (2 * k_dim + v_dim);
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        split_deltanet_qkv_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            conv_out.as_arg(),
            q_out.as_arg(),
            k_out.as_arg(),
            v_out.as_arg(),
            batch as u32,
            k_dim as u32,
            v_dim as u32,
        );
    }
    dev.record_launch();
}

pub fn signed_sqrt_dot_gate(
    dev: &UmaDevice,
    x_norm: &GpuBuffer,
    k_norm: &GpuBuffer,
    weight_opt: Option<&GpuBuffer>,
    value: &GpuBuffer,
    dst: &GpuBuffer,
    batch: usize,
    hc: usize,
    hidden: usize,
    add_to_dst: bool,
) {
    let cube_dim = dev.cube_dim_1d(256);
    let has_w = weight_opt.is_some();
    let w_buf = weight_opt.unwrap_or(x_norm);
    unsafe {
        signed_sqrt_dot_gate_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, hc as u32, 1),
            CubeDim::new_1d(cube_dim),
            x_norm.as_arg(),
            k_norm.as_arg(),
            w_buf.as_arg(),
            value.as_arg(),
            dst.as_arg(),
            hc as u32,
            hidden as u32,
            has_w,
            add_to_dst,
        );
    }
    dev.record_launch();
}

pub fn mul_broadcast_row(
    dev: &UmaDevice,
    buf: &GpuBuffer,
    vec: &GpuBuffer,
    batch: usize,
    cols: usize,
) {
    let cubes = ((batch * cols) as u32).div_ceil(256);
    unsafe {
        mul_broadcast_row_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            buf.as_arg(),
            vec.as_arg(),
            batch as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}

pub fn scale_rows_by_vec(
    dev: &UmaDevice,
    buf: &GpuBuffer,
    scales: &GpuBuffer,
    batch: usize,
    row_elems: usize,
) {
    let cubes = ((batch * row_elems) as u32).div_ceil(256);
    unsafe {
        scale_rows_by_vec_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            buf.as_arg(),
            scales.as_arg(),
            batch as u32,
            row_elems as u32,
        );
    }
    dev.record_launch();
}

pub fn interleave_pair(
    dev: &UmaDevice,
    a: &GpuBuffer,
    b: &GpuBuffer,
    dst: &GpuBuffer,
    batch: usize,
    cols: usize,
) {
    let cubes = ((batch * 2 * cols) as u32).div_ceil(256);
    unsafe {
        interleave_pair_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            a.as_arg(),
            b.as_arg(),
            dst.as_arg(),
            batch as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}

pub fn extract_strided_cols(
    dev: &UmaDevice,
    src_wide: &GpuBuffer,
    dst_slice: &GpuBuffer,
    batch: usize,
    wide_cols: usize,
    col_off: usize,
    slice_cols: usize,
) {
    let cubes = ((batch * slice_cols) as u32).div_ceil(256);
    unsafe {
        strided_cols_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            src_wide.as_arg(),
            dst_slice.as_arg(),
            batch as u32,
            wide_cols as u32,
            col_off as u32,
            slice_cols as u32,
            false,
        );
    }
    dev.record_launch();
}

pub fn scatter_strided_cols(
    dev: &UmaDevice,
    src_slice: &GpuBuffer,
    dst_wide: &GpuBuffer,
    batch: usize,
    wide_cols: usize,
    col_off: usize,
    slice_cols: usize,
) {
    let cubes = ((batch * slice_cols) as u32).div_ceil(256);
    unsafe {
        strided_cols_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            src_slice.as_arg(),
            dst_wide.as_arg(),
            batch as u32,
            wide_cols as u32,
            col_off as u32,
            slice_cols as u32,
            true,
        );
    }
    dev.record_launch();
}

pub fn mean_cols(dev: &UmaDevice, src: &GpuBuffer, dst: &GpuBuffer, batch: usize, cols: usize) {
    let cubes = (batch as u32).div_ceil(256);
    unsafe {
        mean_cols_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            src.as_arg(),
            dst.as_arg(),
            batch as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}

#[inline]
fn select_bf16_comm_buffers(
    dev: &UmaDevice,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> (GpuBuffer, GpuBuffer) {
    if len == scratch.comm_b1_len {
        (
            scratch.comm_b1_bf16_tx.clone(),
            scratch.comm_b1_bf16_rx.clone(),
        )
    } else {
        scratch.ensure_mm_comm_buf(dev, len);
        (
            scratch.mm_comm_bf16_tx.clone(),
            scratch.mm_comm_bf16_rx.clone(),
        )
    }
}

#[inline]
fn select_f32_comm_buffer(
    dev: &UmaDevice,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> GpuBuffer {
    if len == scratch.comm_b1_len {
        scratch.comm_b1_f32.clone()
    } else {
        scratch.ensure_mm_comm_buf(dev, len);
        scratch.mm_comm_buf.clone()
    }
}

/// Pack `buf[..len]` into BF16, exchange across peers, write summed peer BF16 into a GPU buffer,
/// and return that `GpuBuffer` (`comm_b1_bf16_rx` on `b=1` or `mm_comm_bf16_rx` otherwise).
pub fn dist_exchange_gpu_bf16_peer(
    dev: &UmaDevice,
    comm: &dyn CommBackend,
    buf: &GpuBuffer,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<Option<GpuBuffer>> {
    if len == 0
        || comm.world_size() < 2
        || !matches!(comm.wire_dtype(), WireDType::Bf16)
        || !len.is_multiple_of(2)
    {
        return Ok(None);
    }
    let (tx_buf, rx_buf) = select_bf16_comm_buffers(dev, scratch, len);
    uma_quant_kernels::pack_f32_to_bf16_u32(dev, buf, &tx_buf, len);
    let n_bytes = len * 2;
    let tx_bytes = dev.read_bytes(&tx_buf)?;
    let mut received = false;
    match comm.exchange_all_peers_bf16_sum_in_place(&tx_bytes[..n_bytes], &mut |rmr| {
        dev.write_bytes(&rx_buf, rmr);
        received = true;
    }) {
        Ok(()) if received => Ok(Some(rx_buf)),
        Ok(()) => Ok(None),
        Err(dubu_dist::DistError::Unsupported(_)) => Ok(None),
        Err(e) => Err(ModelError::Unsupported(e.to_string())),
    }
}

/// Zero-allocation in-place GPU Tensor Parallel AllReduce (`buf += peer_sums`) over `WireDType`.
/// Uses compact fixed `h`-sized staging buffers on `b=1` decode so prefill does not bloat readbacks.
pub fn dist_tp_allreduce_gpu_inplace(
    dev: &UmaDevice,
    comm: &dyn CommBackend,
    buf: &GpuBuffer,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<()> {
    if len == 0 || comm.world_size() < 2 {
        return Ok(());
    }
    if let Some(rx_buf) = dist_exchange_gpu_bf16_peer(dev, comm, buf, scratch, len)? {
        uma_quant_kernels::add_f32_with_bf16_u32(dev, buf, &rx_buf, buf, len);
        return Ok(());
    }

    let f32_buf = select_f32_comm_buffer(dev, scratch, len);
    copy_slice(dev, buf, &f32_buf, 0, 0, len);
    let vals = dev.read_f32(&f32_buf)?;
    scratch.mm_comm_host.clear();
    scratch.mm_comm_host.extend_from_slice(&vals[..len]);
    comm.all_reduce_sum_f32(&mut scratch.mm_comm_host)
        .map_err(|e| ModelError::Unsupported(e.to_string()))?;
    dev.write_bytes(&f32_buf, bytemuck::cast_slice(&scratch.mm_comm_host[..len]));
    copy_slice(dev, &f32_buf, buf, 0, 0, len);
    Ok(())
}

/// Zero-allocation Pipeline Parallel activation send from `residual[..len]` to `dst_rank`.
pub fn dist_pp_send_residual(
    dev: &UmaDevice,
    comm: &dyn CommBackend,
    dst_rank: usize,
    tag: u64,
    residual: &GpuBuffer,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    if matches!(comm.wire_dtype(), WireDType::Bf16) && len.is_multiple_of(2) {
        let (tx_buf, _) = select_bf16_comm_buffers(dev, scratch, len);
        uma_quant_kernels::pack_f32_to_bf16_u32(dev, residual, &tx_buf, len);
        let n_bytes = len * 2;
        let tx_bytes = dev.read_bytes(&tx_buf)?;
        comm.send_bytes(dst_rank, tag, &tx_bytes[..n_bytes])
            .map_err(|e| ModelError::Unsupported(e.to_string()))
    } else {
        let f32_buf = select_f32_comm_buffer(dev, scratch, len);
        copy_slice(dev, residual, &f32_buf, 0, 0, len);
        let vals = dev.read_f32(&f32_buf)?;
        dubu_dist::send_activations_f32(comm, dst_rank, tag, &vals[..len])
            .map_err(|e| ModelError::Unsupported(e.to_string()))
    }
}

/// Zero-allocation Pipeline Parallel activation receive into `residual[..len]` from `src_rank`.
pub fn dist_pp_recv_residual(
    dev: &UmaDevice,
    comm: &dyn CommBackend,
    src_rank: usize,
    tag: u64,
    residual: &GpuBuffer,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    if matches!(comm.wire_dtype(), WireDType::Bf16) && len.is_multiple_of(2) {
        let (_, rx_buf) = select_bf16_comm_buffers(dev, scratch, len);
        let n_bytes = len * 2;
        if scratch.mm_comm_bf16_rx_host.len() < n_bytes {
            scratch.mm_comm_bf16_rx_host.resize(n_bytes, 0);
        }
        comm.recv_bytes(src_rank, tag, &mut scratch.mm_comm_bf16_rx_host[..n_bytes])
            .map_err(|e| ModelError::Unsupported(e.to_string()))?;
        dev.write_bytes(&rx_buf, &scratch.mm_comm_bf16_rx_host[..n_bytes]);
        uma_quant_kernels::unpack_bf16_u32_to_f32(dev, &rx_buf, residual, len);
        Ok(())
    } else {
        let vals = dubu_dist::recv_activations_f32(comm, src_rank, tag, len)
            .map_err(|e| ModelError::Unsupported(e.to_string()))?;
        let f32_buf = select_f32_comm_buffer(dev, scratch, len);
        dev.write_bytes(&f32_buf, bytemuck::cast_slice(&vals[..len]));
        copy_slice(dev, &f32_buf, residual, 0, 0, len);
        Ok(())
    }
}

// ---------- Weight Loading Helpers (GPU + CPU) ----------

pub fn load_matrix(
    dev: &UmaDevice,
    gguf: &GgufFile,
    name: &str,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<WeightMatrix> {
    let info = gguf.tensor_info(name)?;
    let (rows, cols) = info.matrix_shape()?;
    let raw = gguf.tensor_bytes(name)?;
    let prep = prepare_raw_slice(name, info.ggml_type, rows, cols, raw, opts.repack_soa)?;
    let wm = upload_matrix(dev, prep);
    *bytes += wm.gpu_bytes();
    Ok(wm)
}

pub fn load_opt_matrix(
    dev: &UmaDevice,
    gguf: &GgufFile,
    name: &str,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Option<WeightMatrix>> {
    if gguf.tensors.contains_key(name) {
        Ok(Some(load_matrix(dev, gguf, name, opts, bytes)?))
    } else {
        Ok(None)
    }
}

pub fn load_vec(
    dev: &UmaDevice,
    gguf: &GgufFile,
    name: &str,
    bytes: &mut u64,
) -> Result<GpuBuffer> {
    let v = read_f32_vector(gguf, name)?;
    let buf = dev.create_f32(&v);
    *bytes += buf.byte_len() as u64;
    Ok(buf)
}

pub fn load_opt_vec(
    dev: &UmaDevice,
    gguf: &GgufFile,
    name: &str,
    bytes: &mut u64,
) -> Result<Option<GpuBuffer>> {
    if gguf.tensors.contains_key(name) {
        Ok(Some(load_vec(dev, gguf, name, bytes)?))
    } else {
        Ok(None)
    }
}

pub fn load_matrix_any(
    dev: &UmaDevice,
    gguf: &GgufFile,
    names: &[&str],
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<WeightMatrix> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            return load_matrix(dev, gguf, name, opts, bytes);
        }
    }
    Err(ModelError::Unsupported(format!(
        "missing matrix tensor (tried: {})",
        names.join(", ")
    )))
}

pub fn load_opt_matrix_any(
    dev: &UmaDevice,
    gguf: &GgufFile,
    names: &[&str],
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Option<WeightMatrix>> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            return load_opt_matrix(dev, gguf, name, opts, bytes);
        }
    }
    Ok(None)
}

pub fn load_vec_any(
    dev: &UmaDevice,
    gguf: &GgufFile,
    names: &[&str],
    bytes: &mut u64,
) -> Result<GpuBuffer> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            return load_vec(dev, gguf, name, bytes);
        }
    }
    Err(ModelError::Unsupported(format!(
        "missing vector tensor (tried: {})",
        names.join(", ")
    )))
}

pub fn load_opt_vec_any(
    dev: &UmaDevice,
    gguf: &GgufFile,
    names: &[&str],
    bytes: &mut u64,
) -> Result<Option<GpuBuffer>> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            return load_opt_vec(dev, gguf, name, bytes);
        }
    }
    Ok(None)
}

pub fn load_opt_host_vec(gguf: &GgufFile, name: &str) -> Result<Option<Vec<f32>>> {
    if gguf.tensors.contains_key(name) {
        Ok(Some(read_f32_vector(gguf, name)?))
    } else {
        Ok(None)
    }
}

pub fn load_3d_matrix_slices(
    dev: &UmaDevice,
    gguf: &GgufFile,
    name: &str,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Vec<WeightMatrix>> {
    let info = gguf.tensor_info(name)?;
    let (slices, rows, cols) = info.shape_3d()?;
    let mut out = Vec::with_capacity(slices);
    for s in 0..slices {
        let raw = gguf.tensor_3d_slice_bytes(name, s)?;
        let prep = prepare_raw_slice(
            &format!("{name}.{s}"),
            info.ggml_type,
            rows,
            cols,
            raw,
            opts.repack_soa,
        )?;
        let wm = upload_matrix(dev, prep);
        *bytes += wm.gpu_bytes();
        out.push(wm);
    }
    Ok(out)
}

/// Shared MoE + Dense + Shared Expert FFN block across all frontier architectures.
#[allow(clippy::large_enum_variant)]
pub enum FrontierFfnWeights {
    InklingPacked {
        router: WeightMatrix,
        bias: Option<GpuBuffer>,
        gate_up: GpuBuffer,
        down: GpuBuffer,
        down_type: DType,
    },
    Dense {
        gate: WeightMatrix,
        up: WeightMatrix,
        down: WeightMatrix,
    },
    Moe {
        router: WeightMatrix,
        exp_probs_b: Option<Vec<f32>>,
        experts: Vec<ExpertWeights>,
        shared_gate: Option<WeightMatrix>,
        shared_up: Option<WeightMatrix>,
        shared_down: Option<WeightMatrix>,
        shared_gate_inp: Option<WeightMatrix>,
    },
    PackedMoe {
        router: WeightMatrix,
        exp_probs_b: Option<GpuBuffer>,
        gate: PackedMoeProj,
        up: PackedMoeProj,
        down: PackedMoeProj,
        shared_gate: Option<WeightMatrix>,
        shared_up: Option<WeightMatrix>,
        shared_down: Option<WeightMatrix>,
        shared_gate_inp: Option<WeightMatrix>,
        d_ff_local: usize,
    },
}

impl FrontierFfnWeights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        match self {
            Self::InklingPacked {
                router,
                bias,
                gate_up,
                down,
                ..
            } => {
                let per_expert = (gate_up.byte_len() + down.byte_len()) / router.rows();
                router.gpu_bytes()
                    + bias.as_ref().map_or(0, |b| b.byte_len() as u64)
                    + (per_expert * n_experts_used.min(router.rows())) as u64
            }
            Self::Dense { gate, up, down } => gate.gpu_bytes() + up.gpu_bytes() + down.gpu_bytes(),
            Self::Moe {
                router,
                experts,
                shared_gate,
                shared_up,
                shared_down,
                shared_gate_inp,
                ..
            } => {
                let mut total = router.gpu_bytes();
                if let Some(ex) = experts.first() {
                    total += (ex.gate.gpu_bytes() + ex.up.gpu_bytes() + ex.down.gpu_bytes())
                        * (n_experts_used as u64);
                }
                for m in [shared_gate, shared_up, shared_down, shared_gate_inp]
                    .into_iter()
                    .flatten()
                {
                    total += m.gpu_bytes();
                }
                total
            }
            Self::PackedMoe {
                router,
                exp_probs_b,
                gate,
                up,
                down,
                shared_gate,
                shared_up,
                shared_down,
                shared_gate_inp,
                ..
            } => {
                let mut total = router.gpu_bytes()
                    + exp_probs_b.as_ref().map_or(0, |b| b.byte_len() as u64)
                    + gate.active_gpu_bytes(n_experts_used)
                    + up.active_gpu_bytes(n_experts_used)
                    + down.active_gpu_bytes(n_experts_used);
                for m in [shared_gate, shared_up, shared_down, shared_gate_inp]
                    .into_iter()
                    .flatten()
                {
                    total += m.gpu_bytes();
                }
                total
            }
        }
    }
}

pub fn load_frontier_ffn_weights(
    dev: &UmaDevice,
    gguf: &GgufFile,
    l: usize,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<FrontierFfnWeights> {
    let is_dense = cfg.n_experts == 0 || l < cfg.frontier.n_layer_dense_lead;
    if is_dense {
        let gate = load_matrix(dev, gguf, &format!("blk.{l}.ffn_gate.weight"), opts, bytes)?;
        let up = load_matrix(dev, gguf, &format!("blk.{l}.ffn_up.weight"), opts, bytes)?;
        let down = load_matrix(dev, gguf, &format!("blk.{l}.ffn_down.weight"), opts, bytes)?;
        return Ok(FrontierFfnWeights::Dense { gate, up, down });
    }

    let router = load_matrix(
        dev,
        gguf,
        &format!("blk.{l}.ffn_gate_inp.weight"),
        opts,
        bytes,
    )?;
    let exp_probs_b = load_opt_host_vec(gguf, &format!("blk.{l}.exp_probs_b.bias"))?
        .or(load_opt_host_vec(
            gguf,
            &format!("blk.{l}.ffn_exp_probs_b"),
        )?)
        .or(load_opt_host_vec(
            gguf,
            &format!("blk.{l}.ffn_exp_probs_b.weight"),
        )?);

    let mut experts = Vec::with_capacity(cfg.n_experts);
    let gate_up_3d = format!("blk.{l}.ffn_gate_up_exps.weight");
    let gate_3d = format!("blk.{l}.ffn_gate_exps.weight");
    let up_3d = format!("blk.{l}.ffn_up_exps.weight");
    let down_3d = format!("blk.{l}.ffn_down_exps.weight");

    if gguf.tensors.contains_key(&gate_up_3d) && gguf.tensors.contains_key(&down_3d) {
        let gu_info = gguf.tensor_info(&gate_up_3d)?;
        let (slices, total_rows, cols) = gu_info.shape_3d()?;
        let half_rows = total_rows / 2;
        let down_info = gguf.tensor_info(&down_3d)?;
        let (down_slices, d_rows, d_cols) = down_info.shape_3d()?;
        // Inkling Mini uses Q5_K gate/up and alternates Q5_1 and Q8_0 down projections.
        // Keep all expert IDs, weights and activations on device across the entire batch.
        let down_type = down_info.ggml_type.to_dtype()?;
        if matches!(cfg.frontier.ffn_activation, FfnActivation::SiTu)
            && cfg.frontier.expert_gating_sigmoid
            && !cfg.frontier.has_shared_expert
            && gu_info.ggml_type.to_dtype()? == DType::Q5_K
            && matches!(down_type, DType::Q5_1 | DType::Q8_0)
            && cfg.n_experts <= 512
            && (1..=32).contains(&cfg.n_experts_used)
            && cfg.n_experts_used <= cfg.n_experts
        {
            if slices != cfg.n_experts
                || down_slices != slices
                || router.rows() != slices
                || router.cols() != cfg.hidden_size
                || cols != cfg.hidden_size
                || d_rows != cols
                || total_rows != 2 * cfg.expert_intermediate_size
                || d_cols != half_rows
                || !cols.is_multiple_of(256)
                || !d_cols.is_multiple_of(32)
                || exp_probs_b.as_ref().is_some_and(|b| b.len() != slices)
            {
                return Err(crate::config::ModelError::Unsupported(format!(
                    "invalid Inkling expert layout at layer {l}"
                )));
            }
            let gate_up = dev.create_u32_from_bytes(gguf.tensor_bytes(&gate_up_3d)?);
            let down = dev.create_u32_from_bytes(gguf.tensor_bytes(&down_3d)?);
            let bias = exp_probs_b.as_deref().map(|b| dev.create_f32(b));
            *bytes += (gate_up.byte_len()
                + down.byte_len()
                + bias.as_ref().map_or(0, GpuBuffer::byte_len)) as u64;
            return Ok(FrontierFfnWeights::InklingPacked {
                router,
                bias,
                gate_up,
                down,
                down_type,
            });
        }
        for e in 0..slices.min(cfg.n_experts) {
            let gu_raw = gguf.tensor_3d_slice_bytes(&gate_up_3d, e)?;
            let half_bytes = gu_raw.len() / 2;
            let gp = prepare_raw_slice(
                &format!("blk.{l}.ffn_gate.{e}"),
                gu_info.ggml_type,
                half_rows,
                cols,
                &gu_raw[..half_bytes],
                opts.repack_soa,
            )?;
            let up = prepare_raw_slice(
                &format!("blk.{l}.ffn_up.{e}"),
                gu_info.ggml_type,
                half_rows,
                cols,
                &gu_raw[half_bytes..],
                opts.repack_soa,
            )?;
            let dp_raw = gguf.tensor_3d_slice_bytes(&down_3d, e)?;
            let dp = prepare_raw_slice(
                &format!("blk.{l}.ffn_down.{e}"),
                down_info.ggml_type,
                d_rows,
                d_cols,
                dp_raw,
                opts.repack_soa,
            )?;
            let gate = upload_matrix(dev, gp);
            let up = upload_matrix(dev, up);
            let down = upload_matrix(dev, dp);
            *bytes += gate.gpu_bytes() + up.gpu_bytes() + down.gpu_bytes();
            experts.push(ExpertWeights { gate, up, down });
        }
    } else if gguf.tensors.contains_key(&gate_3d)
        && gguf.tensors.contains_key(&up_3d)
        && gguf.tensors.contains_key(&down_3d)
    {
        let gates = load_3d_matrix_slices(dev, gguf, &gate_3d, opts, bytes)?;
        let ups = load_3d_matrix_slices(dev, gguf, &up_3d, opts, bytes)?;
        let downs = load_3d_matrix_slices(dev, gguf, &down_3d, opts, bytes)?;
        for ((g, u), d) in gates.into_iter().zip(ups).zip(downs) {
            experts.push(ExpertWeights {
                gate: g,
                up: u,
                down: d,
            });
        }
    } else {
        for e in 0..cfg.n_experts {
            let gate = load_matrix(
                dev,
                gguf,
                &format!("blk.{l}.ffn_gate.{e}.weight"),
                opts,
                bytes,
            )?;
            let up = load_matrix(
                dev,
                gguf,
                &format!("blk.{l}.ffn_up.{e}.weight"),
                opts,
                bytes,
            )?;
            let down = load_matrix(
                dev,
                gguf,
                &format!("blk.{l}.ffn_down.{e}.weight"),
                opts,
                bytes,
            )?;
            experts.push(ExpertWeights { gate, up, down });
        }
    }

    let shared_gate = load_opt_matrix(
        dev,
        gguf,
        &format!("blk.{l}.ffn_gate_shexp.weight"),
        opts,
        bytes,
    )?;
    let shared_up = load_opt_matrix(
        dev,
        gguf,
        &format!("blk.{l}.ffn_up_shexp.weight"),
        opts,
        bytes,
    )?;
    let shared_down = load_opt_matrix(
        dev,
        gguf,
        &format!("blk.{l}.ffn_down_shexp.weight"),
        opts,
        bytes,
    )?;
    let shared_gate_inp = load_opt_matrix(
        dev,
        gguf,
        &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
        opts,
        bytes,
    )?;

    Ok(FrontierFfnWeights::Moe {
        router,
        exp_probs_b,
        experts,
        shared_gate,
        shared_up,
        shared_down,
        shared_gate_inp,
    })
}

pub fn apply_ffn_activation_gpu(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    gate: &GpuBuffer,
    up: &GpuBuffer,
    out: &GpuBuffer,
    len: usize,
) {
    match cfg.frontier.ffn_activation {
        FfnActivation::SwiGlu => activation::fused_swiglu(dev, gate, up, out, len),
        FfnActivation::GeGlu => activation::fused_geglu(dev, gate, up, out, len),
        FfnActivation::SwiGluOai => activation::fused_swiglu_oai(
            dev,
            gate,
            up,
            out,
            len,
            cfg.frontier.swiglu_oai_alpha,
            cfg.frontier.swiglu_oai_limit,
        ),
        FfnActivation::SiTu => activation::fused_situ(
            dev,
            gate,
            up,
            out,
            len,
            cfg.frontier.inkling2.situ_beta,
            cfg.frontier.inkling2.situ_linear_beta,
        ),
        FfnActivation::SwiGluClamped => activation::fused_swiglu_clamped(
            dev,
            gate,
            up,
            out,
            len,
            cfg.frontier.swiglu_clamp_limit,
        ),
        FfnActivation::ReluSqrClamped => {
            if !std::ptr::eq(up, out) {
                copy_slice(dev, up, out, 0, 0, len);
            }
            activation::relu_sqr_tanh_clamp_inplace(
                dev,
                out,
                len,
                cfg.frontier.nemochonk.relu_sqr_limit,
            );
        }
    }
}

fn try_fused_swiglu_ffn_b1(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    gate: &WeightMatrix,
    up: &WeightMatrix,
    down: &WeightMatrix,
    inp: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    scratch: &mut ExecutionScratch,
    prequant_x_q8: bool,
) -> bool {
    let h = gate.cols();
    let inter = gate.rows();
    if batch != 1
        || inter > 2048
        || cfg.frontier.ffn_activation != FfnActivation::SwiGlu
        || !dev.has_fixed_plane_dim(32)
        || !down.supports_fwht_q8_1_dp4a(dev)
        || !h.is_multiple_of(32)
        || !inter.is_multiple_of(32)
        || !matches!(
            (gate, up),
            (WeightMatrix::UProg24 { .. }, WeightMatrix::UProg24 { .. })
                | (WeightMatrix::UProg45 { .. }, WeightMatrix::UProg45 { .. })
                | (WeightMatrix::UProg46 { .. }, WeightMatrix::UProg46 { .. })
        )
    {
        return false;
    }
    if prequant_x_q8 {
        if scratch.x_q8_qs.len < (h / 4).next_multiple_of(4)
            || scratch.x_q8_scales.len < h / 32
            || scratch.x_q8_sums.len < h / 32
            || scratch.x_q8_qs_alt.len < (inter / 4).next_multiple_of(4)
            || scratch.x_q8_scales_alt.len < inter / 32
            || scratch.x_q8_sums_alt.len < inter / 32
        {
            return false;
        }
    } else {
        scratch.ensure_x_q8_1(dev, 1, h.max(inter));
        uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
            dev,
            inp,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            h,
        );
    }
    match (gate, up) {
        (
            WeightMatrix::UProg24 {
                plane_hi: g_hi,
                plane_lo: g_lo,
                scales: g_sc,
                ..
            },
            WeightMatrix::UProg24 {
                plane_hi: u_hi,
                plane_lo: u_lo,
                scales: u_sc,
                ..
            },
        ) => {
            uma_quant_kernels::gemv_uprog24_gate_up_swiglu_fwht_q8_1_blocksum_b1(
                dev,
                g_hi,
                g_lo,
                g_sc,
                u_hi,
                u_lo,
                u_sc,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                inter,
                h,
            );
        }
        (
            WeightMatrix::UProg45 {
                plane_b4: g_b4,
                plane_b1: g_b1,
                scales: g_sc,
                ..
            },
            WeightMatrix::UProg45 {
                plane_b4: u_b4,
                plane_b1: u_b1,
                scales: u_sc,
                ..
            },
        ) => {
            uma_quant_kernels::gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1(
                dev,
                g_b4,
                g_b1,
                g_sc,
                u_b4,
                u_b1,
                u_sc,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                inter,
                h,
                5,
            );
        }
        (
            WeightMatrix::UProg46 {
                plane_b4: g_b4,
                plane_b2: g_b2,
                scales: g_sc,
                ..
            },
            WeightMatrix::UProg46 {
                plane_b4: u_b4,
                plane_b2: u_b2,
                scales: u_sc,
                ..
            },
        ) => {
            uma_quant_kernels::gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1(
                dev,
                g_b4,
                g_b2,
                g_sc,
                u_b4,
                u_b2,
                u_sc,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                inter,
                h,
                6,
            );
        }
        _ => unreachable!(),
    }
    down.linear_prequantized_fwht_q8_1_blocksum(
        dev,
        &scratch.x_q8_qs_alt,
        &scratch.x_q8_scales_alt,
        &scratch.x_q8_sums_alt,
        out,
    )
}

#[derive(Debug, Default, Clone, Copy)]
pub struct PackedMoeProf {
    pub router_ms: f64,
    pub shexp_ms: f64,
    pub moe_s1_ms: f64,
    pub moe_s2_ms: f64,
}

/// Executes dense or MoE (+ optional shared expert) FFN on GPU, writing result into `out_buf` (`[batch, hidden_size]`).
/// Optionally accepts pre-computed router input (`router_inp_opt`) for Gemma 4's normalized/scaled MoE router.
pub fn gpu_forward_ffn(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    ffn: &FrontierFfnWeights,
    inp: &GpuBuffer,
    router_inp_opt: Option<&GpuBuffer>,
    out_buf: &GpuBuffer,
    batch: usize,
    scratch: &mut ExecutionScratch,
) -> Result<()> {
    gpu_forward_ffn_ex(
        dev,
        cfg,
        ffn,
        inp,
        router_inp_opt,
        out_buf,
        batch,
        scratch,
        false,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_ffn_ex(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    ffn: &FrontierFfnWeights,
    inp: &GpuBuffer,
    router_inp_opt: Option<&GpuBuffer>,
    out_buf: &GpuBuffer,
    batch: usize,
    scratch: &mut ExecutionScratch,
    prequant_x_q8: bool,
    mut moe_prof: Option<&mut PackedMoeProf>,
) -> Result<()> {
    let h = cfg.hidden_size;
    match ffn {
        FrontierFfnWeights::InklingPacked {
            router,
            bias,
            gate_up,
            down,
            down_type,
        } => {
            let k = cfg.n_experts_used;
            let width = cfg.expert_intermediate_size;
            let router_input = router_inp_opt.unwrap_or(inp);
            let renorm = cfg.frontier.expert_weights_norm && k > 1;
            let scale = cfg.frontier.expert_weights_scale;
            if batch == 1
                && cfg.n_experts * h <= 65_536
                && let WeightMatrix::F32 { buf, .. } = router
            {
                moe::moe_router_gemv_topk_sigmoid_bias_b1(
                    dev,
                    buf,
                    router_input,
                    bias.as_ref(),
                    &scratch.q4_moe_top_idx,
                    &scratch.q4_moe_top_w,
                    cfg.n_experts,
                    h,
                    k,
                    renorm,
                    scale,
                );
            } else {
                router.linear(
                    dev,
                    router_input,
                    &scratch.moe_router_logits,
                    &scratch.partial_scratch,
                    batch,
                );
                moe::moe_topk_sigmoid_bias(
                    dev,
                    &scratch.moe_router_logits,
                    bias.as_ref(),
                    &scratch.q4_moe_top_idx,
                    &scratch.q4_moe_top_w,
                    batch,
                    cfg.n_experts,
                    k,
                    renorm,
                    scale,
                );
            }
            let ink = &cfg.frontier.inkling2;
            moe::inkling_gate_up(
                dev,
                gate_up,
                inp,
                &scratch.q4_moe_top_idx,
                &scratch.q4_moe_act,
                batch,
                h,
                width,
                k,
                ink.situ_beta,
                ink.situ_linear_beta,
            );
            moe::moe_stage2_ggml_raw(
                dev,
                down,
                *down_type,
                &scratch.q4_moe_act,
                &scratch.q4_moe_top_idx,
                &scratch.q4_moe_top_w,
                out_buf,
                batch,
                h,
                width,
                k,
            );
            Ok(())
        }
        FrontierFfnWeights::Dense { gate, up, down } => {
            let inter = gate.rows();
            if !try_fused_swiglu_ffn_b1(
                dev,
                cfg,
                gate,
                up,
                down,
                inp,
                out_buf,
                batch,
                scratch,
                prequant_x_q8,
            ) {
                let g_buf = scratch.gate.clone();
                let u_buf = scratch.up.clone();
                linear_normed_group_prequant_fwht(
                    dev,
                    scratch,
                    inp,
                    batch,
                    h,
                    prequant_x_q8,
                    &[(gate, &g_buf), (up, &u_buf)],
                );
                apply_ffn_activation_gpu(
                    dev,
                    cfg,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    batch * inter,
                );
                linear_blocksum(dev, scratch, down, &g_buf, out_buf, batch);
            }
            Ok(())
        }
        FrontierFfnWeights::Moe {
            router,
            exp_probs_b,
            experts,
            shared_gate,
            shared_up,
            shared_down,
            shared_gate_inp,
        } => {
            let n_exp = experts.len();
            let k_used = cfg.n_experts_used.min(n_exp).max(1);
            let mut out_host = vec![0.0f32; batch * h];
            let router_src = router_inp_opt.unwrap_or(inp);
            let tok_in_buf = dev.empty_f32(h);
            let router_row_buf = dev.empty_f32(h);

            for t in 0..batch {
                copy_slice(dev, inp, &tok_in_buf, t * h, 0, h);
                copy_slice(dev, router_src, &router_row_buf, t * h, 0, h);
                router.linear(
                    dev,
                    &router_row_buf,
                    &scratch.moe_router_logits,
                    &scratch.partial_scratch,
                    1,
                );
                let weights = if cfg.frontier.expert_gating_sigmoid {
                    let logits = dev.read_f32(&scratch.moe_router_logits)?;
                    logits[..n_exp]
                        .iter()
                        .map(|&z| 1.0 / (1.0 + (-z).exp()))
                        .collect::<Vec<_>>()
                } else {
                    activation::softmax_rows(
                        dev,
                        &scratch.moe_router_logits,
                        &scratch.moe_probs,
                        1,
                        n_exp,
                    );
                    dev.read_f32(&scratch.moe_probs)?[..n_exp].to_vec()
                };

                let mut scored: Vec<(usize, f32)> = (0..n_exp)
                    .map(|i| {
                        let bias = exp_probs_b.as_ref().map(|b| b[i]).unwrap_or(0.0);
                        (i, weights[i] + bias)
                    })
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));

                let raw_selected: Vec<(usize, f32)> = scored[..k_used]
                    .iter()
                    .map(|&(idx, _)| (idx, weights[idx]))
                    .collect();
                let sum_w: f32 = raw_selected.iter().map(|&(_, w)| w).sum();
                let scale = cfg.frontier.expert_weights_scale;

                sampling::zero_f32(dev, &scratch.moe_accum, h);
                for (ex_id, w_val) in raw_selected {
                    let eff_w = if cfg.frontier.expert_weights_norm && k_used > 1 {
                        (w_val / sum_w.max(1e-9)) * scale
                    } else {
                        w_val * scale
                    };
                    let ex = &experts[ex_id];
                    let e_inter = ex.gate.rows();
                    ex.gate
                        .linear(dev, &tok_in_buf, &scratch.gate, &scratch.partial_scratch, 1);
                    ex.up
                        .linear(dev, &tok_in_buf, &scratch.up, &scratch.partial_scratch, 1);
                    apply_ffn_activation_gpu(
                        dev,
                        cfg,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.gate,
                        e_inter,
                    );
                    ex.down.linear(
                        dev,
                        &scratch.gate,
                        &scratch.ffn_out,
                        &scratch.partial_scratch,
                        1,
                    );
                    sampling::scale_add_f32(dev, &scratch.moe_accum, &scratch.ffn_out, eff_w, h);
                }

                // Shared expert (+ optional sigmoid shared gate)
                if let (Some(sg), Some(su), Some(sd)) = (shared_gate, shared_up, shared_down) {
                    let sh_inter = sg.rows();
                    sg.linear(dev, &tok_in_buf, &scratch.gate, &scratch.partial_scratch, 1);
                    su.linear(dev, &tok_in_buf, &scratch.up, &scratch.partial_scratch, 1);
                    activation::fused_swiglu(
                        dev,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.gate,
                        sh_inter,
                    );
                    sd.linear(
                        dev,
                        &scratch.gate,
                        &scratch.ffn_out,
                        &scratch.partial_scratch,
                        1,
                    );
                    let gate_scale = if let Some(ginp) = shared_gate_inp {
                        ginp.linear(
                            dev,
                            &tok_in_buf,
                            &scratch.moe_router_logits,
                            &scratch.partial_scratch,
                            1,
                        );
                        let gv = dev.read_f32(&scratch.moe_router_logits)?[0];
                        1.0 / (1.0 + (-gv).exp())
                    } else {
                        1.0
                    };
                    sampling::scale_add_f32(
                        dev,
                        &scratch.moe_accum,
                        &scratch.ffn_out,
                        gate_scale,
                        h,
                    );
                }

                let acc_host = dev.read_f32(&scratch.moe_accum)?;
                out_host[t * h..(t + 1) * h].copy_from_slice(&acc_host[..h]);
            }

            let uploaded = dev.create_f32(&out_host);
            copy_slice(dev, &uploaded, out_buf, 0, 0, batch * h);
            Ok(())
        }
        FrontierFfnWeights::PackedMoe {
            router,
            exp_probs_b,
            gate,
            up,
            down,
            shared_gate,
            shared_up,
            shared_down,
            shared_gate_inp,
            d_ff_local,
        } => {
            let k = cfg.n_experts_used;
            let router_input = router_inp_opt.unwrap_or(inp);
            let renorm = cfg.frontier.expert_weights_norm && k > 1;
            let scale = cfg.frontier.expert_weights_scale;
            let is_sqrtsoftplus = cfg.arch == crate::config::ModelArch::DeepSeekV41
                && cfg.frontier.deepseek41.scoring_func == "sqrtsoftplus";
            let t_rt = moe_prof.as_ref().map(|_| {
                let _ = dev.sync();
                std::time::Instant::now()
            });
            if batch == 1
                && cfg.n_experts <= 512
                && cfg.n_experts * h <= 65_536
                && let WeightMatrix::F32 { buf, .. } = router
            {
                if is_sqrtsoftplus {
                    moe::moe_router_gemv_topk_sqrtsoftplus_bias_b1(
                        dev,
                        buf,
                        router_input,
                        exp_probs_b.as_ref(),
                        &scratch.q4_moe_top_idx,
                        &scratch.q4_moe_top_w,
                        cfg.n_experts,
                        h,
                        k,
                        renorm,
                        scale,
                    );
                } else {
                    moe::moe_router_gemv_topk_sigmoid_bias_b1(
                        dev,
                        buf,
                        router_input,
                        exp_probs_b.as_ref(),
                        &scratch.q4_moe_top_idx,
                        &scratch.q4_moe_top_w,
                        cfg.n_experts,
                        h,
                        k,
                        renorm,
                        scale,
                    );
                }
            } else {
                ExecutionScratch::ensure_gpu_f32(
                    dev,
                    &mut scratch.moe_router_logits,
                    batch * cfg.n_experts,
                );
                router.linear(
                    dev,
                    router_input,
                    &scratch.moe_router_logits,
                    &scratch.partial_scratch,
                    batch,
                );
                if is_sqrtsoftplus {
                    moe::moe_topk_sqrtsoftplus_bias(
                        dev,
                        &scratch.moe_router_logits,
                        exp_probs_b.as_ref(),
                        &scratch.q4_moe_top_idx,
                        &scratch.q4_moe_top_w,
                        batch,
                        cfg.n_experts,
                        k,
                        renorm,
                        scale,
                    );
                } else {
                    moe::moe_topk_sigmoid_bias(
                        dev,
                        &scratch.moe_router_logits,
                        exp_probs_b.as_ref(),
                        &scratch.q4_moe_top_idx,
                        &scratch.q4_moe_top_w,
                        batch,
                        cfg.n_experts,
                        k,
                        renorm,
                        scale,
                    );
                }
            }
            if let (Some(prof), Some(t0)) = (moe_prof.as_deref_mut(), t_rt) {
                let _ = dev.sync();
                prof.router_ms += t0.elapsed().as_secs_f64() * 1e3;
            }

            let (act_kind, p0, p1) = match cfg.frontier.ffn_activation {
                FfnActivation::SwiGlu => (0u32, 0.0f32, 0.0f32),
                FfnActivation::SwiGluOai => (
                    1u32,
                    cfg.frontier.swiglu_oai_alpha,
                    cfg.frontier.swiglu_oai_limit,
                ),
                FfnActivation::SiTu => (
                    2u32,
                    cfg.frontier.inkling2.situ_beta,
                    cfg.frontier.inkling2.situ_linear_beta,
                ),
                FfnActivation::SwiGluClamped => (3u32, 0.0f32, cfg.frontier.swiglu_clamp_limit),
                FfnActivation::ReluSqrClamped => {
                    (4u32, 0.0f32, cfg.frontier.nemochonk.relu_sqr_limit)
                }
                FfnActivation::GeGlu => {
                    return Err(ModelError::Unsupported(
                        "PackedMoe does not support GeGlu activation".to_owned(),
                    ));
                }
            };

            let router_preserves_q8 = matches!(router, WeightMatrix::F32 { .. });
            let prequant_shexp = prequant_x_q8 && router_preserves_q8;
            let (sh_out_opt, sh_gate_opt) =
                if let (Some(sg), Some(su), Some(sd)) = (shared_gate, shared_up, shared_down) {
                    let t_sh = moe_prof.as_ref().map(|_| std::time::Instant::now());
                    let sh_inter = sg.rows();
                    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_shexp_out, batch * h);
                    let sh_out = scratch.hy4_shexp_out.clone();
                    if !try_fused_swiglu_ffn_b1(
                        dev,
                        cfg,
                        sg,
                        su,
                        sd,
                        inp,
                        &sh_out,
                        batch,
                        scratch,
                        prequant_shexp,
                    ) {
                        let g_buf = scratch.gate.clone();
                        let u_buf = scratch.up.clone();
                        linear_normed_group_prequant_fwht(
                            dev,
                            scratch,
                            inp,
                            batch,
                            h,
                            prequant_shexp,
                            &[(sg, &g_buf), (su, &u_buf)],
                        );
                        apply_ffn_activation_gpu(
                            dev,
                            cfg,
                            &scratch.gate,
                            &scratch.up,
                            &scratch.gate,
                            batch * sh_inter,
                        );
                        linear_blocksum(dev, scratch, sd, &g_buf, &sh_out, batch);
                    }
                    let sh_gate_buf = if let Some(ginp) = shared_gate_inp {
                        ExecutionScratch::ensure_gpu_f32(
                            dev,
                            &mut scratch.moe_router_logits,
                            batch.max(cfg.n_experts),
                        );
                        let rlog = scratch.moe_router_logits.clone();
                        linear_blocksum(dev, scratch, ginp, inp, &rlog, batch);
                        Some(rlog)
                    } else {
                        None
                    };
                    if let (Some(prof), Some(t0)) = (moe_prof.as_deref_mut(), t_sh) {
                        let _ = dev.sync();
                        prof.shexp_ms += t0.elapsed().as_secs_f64() * 1e3;
                    }
                    (Some(sh_out), sh_gate_buf)
                } else {
                    (None, None)
                };

            let fused_shared = gpu_forward_packed_moe_exec(
                dev,
                gate,
                up,
                down,
                inp,
                out_buf,
                batch,
                h,
                *d_ff_local,
                k,
                act_kind,
                p0,
                p1,
                sh_out_opt.as_ref(),
                sh_gate_opt.as_ref(),
                moe_prof,
                scratch,
            )?;

            if let Some(sh_out) = sh_out_opt.as_ref()
                && !fused_shared
            {
                if let Some(rlog) = sh_gate_opt.as_ref() {
                    moe::add_sigmoid_gated_inplace(dev, out_buf, sh_out, rlog, batch, h);
                } else {
                    add_inplace(dev, out_buf, sh_out, batch * h);
                }
            }
            Ok(())
        }
    }
}

pub(crate) fn tp_allreduce_f32_inplace(
    dev: &UmaDevice,
    tp_dist: Option<&crate::dist::DistContext>,
    buf: &GpuBuffer,
    tx_buf: &mut GpuBuffer,
    rx_buf: &mut GpuBuffer,
    tx_host: &mut Vec<u8>,
    len: usize,
) -> Result<()> {
    let Some(d) = tp_dist else {
        return Ok(());
    };
    if len == 0 {
        return Ok(());
    }
    if d.world_size() >= 2 && d.comm.wire_dtype() == WireDType::Bf16 && len.is_multiple_of(2) {
        let needed_u32 = len.div_ceil(2);
        if tx_buf.len < needed_u32 {
            *tx_buf = dev.empty_u32(needed_u32.next_power_of_two());
            *rx_buf = dev.empty_u32(needed_u32.next_power_of_two());
        }
        uma_quant_kernels::pack_f32_to_bf16_u32(dev, buf, tx_buf, len);
        let n_bytes = len * 2;
        dev.read_bytes_into(tx_buf, n_bytes, tx_host)?;
        let mut received = false;
        match d
            .comm
            .exchange_all_peers_bf16_sum_in_place(&tx_host[..n_bytes], &mut |rmr| {
                dev.write_bytes(rx_buf, rmr);
                received = true;
            }) {
            Ok(()) if received => {
                uma_quant_kernels::add_f32_with_bf16_u32(dev, buf, rx_buf, buf, len);
                return Ok(());
            }
            Ok(()) => {}
            Err(dubu_dist::DistError::Unsupported(_)) => {}
            Err(e) => return Err(ModelError::Unsupported(e.to_string())),
        }
    }
    let n_bytes = len * 4;
    dev.read_bytes_into(buf, n_bytes, tx_host)?;
    let mut host = vec![0.0f32; len];
    unsafe {
        std::ptr::copy_nonoverlapping(tx_host.as_ptr(), host.as_mut_ptr().cast::<u8>(), n_bytes);
    }
    d.comm
        .all_reduce_sum_f32(&mut host)
        .map_err(|e| ModelError::Unsupported(e.to_string()))?;
    let bytes = unsafe { std::slice::from_raw_parts(host.as_ptr().cast::<u8>(), n_bytes) };
    dev.write_bytes(buf, bytes);
    Ok(())
}

pub(crate) fn packed_moe_supports_b1_blocksum(
    dev: &UmaDevice,
    gate: &PackedMoeProj,
    up: &PackedMoeProj,
    down: &PackedMoeProj,
) -> bool {
    dev.supports_native_dp4a
        && dev.supports_f16
        && dev.plane_size_min >= 16
        && match (gate, up, down) {
            (
                PackedMoeProj::UProg24 {
                    plane_hi: g_hi,
                    plane_lo: g_lo,
                    ..
                },
                PackedMoeProj::UProg24 {
                    plane_hi: u_hi,
                    plane_lo: u_lo,
                    ..
                },
                PackedMoeProj::UProg24 {
                    plane_hi: d_hi,
                    plane_lo: d_lo,
                    ..
                },
            ) => {
                g_hi.len.is_multiple_of(2)
                    && g_lo.len.is_multiple_of(2)
                    && u_hi.len.is_multiple_of(2)
                    && u_lo.len.is_multiple_of(2)
                    && d_hi.len.is_multiple_of(2)
                    && d_lo.len.is_multiple_of(2)
            }
            (
                PackedMoeProj::U3Sliced {
                    plane_b2: g_b2,
                    plane_b1: g_b1,
                    ..
                },
                PackedMoeProj::U3Sliced {
                    plane_b2: u_b2,
                    plane_b1: u_b1,
                    ..
                },
                PackedMoeProj::U3Sliced {
                    plane_b2: d_b2,
                    plane_b1: d_b1,
                    ..
                },
            ) => {
                dev.has_fixed_plane_dim(32)
                    && std::env::var_os("DUBU_MOE_S1_DP4A").is_some()
                    && g_b2.len.is_multiple_of(4)
                    && g_b1.len.is_multiple_of(4)
                    && u_b2.len.is_multiple_of(4)
                    && u_b1.len.is_multiple_of(4)
                    && d_b2.len.is_multiple_of(4)
                    && d_b1.len.is_multiple_of(4)
            }
            (
                PackedMoeProj::U2I8 { plane_b2: g_b2, .. },
                PackedMoeProj::U2I8 { plane_b2: u_b2, .. },
                PackedMoeProj::U2I8 { plane_b2: d_b2, .. },
            ) => {
                dev.has_fixed_plane_dim(32)
                    && std::env::var_os("DUBU_MOE_S1_DP4A").is_some()
                    && g_b2.len.is_multiple_of(4)
                    && u_b2.len.is_multiple_of(4)
                    && d_b2.len.is_multiple_of(4)
            }
            _ => false,
        }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_moe_forward_uma_b1_blocksum(
    dev: &UmaDevice,
    gate: &PackedMoeProj,
    up: &PackedMoeProj,
    down: &PackedMoeProj,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out_buf: &GpuBuffer,
    scratch: &ExecutionScratch,
    in_dim: usize,
    d_ff_local: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
) -> bool {
    try_moe_forward_uma_b1_blocksum_prof(
        dev,
        gate,
        up,
        down,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        top_idx,
        top_w,
        shared_out,
        shared_gate,
        out_buf,
        scratch,
        in_dim,
        d_ff_local,
        k_used,
        alpha,
        limit,
        act_type,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_moe_forward_uma_b1_blocksum_prof(
    dev: &UmaDevice,
    gate: &PackedMoeProj,
    up: &PackedMoeProj,
    down: &PackedMoeProj,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out_buf: &GpuBuffer,
    scratch: &ExecutionScratch,
    in_dim: usize,
    d_ff_local: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
    moe_prof: Option<&mut PackedMoeProf>,
) -> bool {
    if !dev.supports_native_dp4a
        || !dev.supports_f16
        || dev.plane_size_min < 16
        || k_used == 0
        || !in_dim.is_multiple_of(32)
        || !d_ff_local.is_multiple_of(32)
        || x_q8_qs.len < (in_dim / 4).next_multiple_of(4)
        || x_q8_scales.len < in_dim / 32
        || x_q8_sums.len < in_dim / 32
        || scratch.q4_moe_act_qs.len < (k_used * d_ff_local / 4).next_multiple_of(4)
        || scratch.q4_moe_act_sc.len < k_used * d_ff_local / 32
        || scratch.moe_act_q8_sums.len < k_used * d_ff_local / 32
    {
        return false;
    }
    match (gate, up, down) {
        (
            PackedMoeProj::UProg24 {
                plane_hi: g_hi,
                plane_lo: g_lo,
                scales: g_sc,
                ..
            },
            PackedMoeProj::UProg24 {
                plane_hi: u_hi,
                plane_lo: u_lo,
                scales: u_sc,
                ..
            },
            PackedMoeProj::UProg24 {
                plane_hi: d_hi,
                plane_lo: d_lo,
                scales: d_sc,
                ..
            },
        ) if g_hi.len.is_multiple_of(2)
            && g_lo.len.is_multiple_of(2)
            && u_hi.len.is_multiple_of(2)
            && u_lo.len.is_multiple_of(2)
            && d_hi.len.is_multiple_of(2)
            && d_lo.len.is_multiple_of(2) =>
        {
            moe::moe_forward_uprog24_q8_1_blocksum(
                dev,
                g_hi,
                g_lo,
                g_sc,
                u_hi,
                u_lo,
                u_sc,
                d_hi,
                d_lo,
                d_sc,
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
                top_idx,
                top_w,
                &scratch.q4_moe_act_qs,
                &scratch.q4_moe_act_sc,
                &scratch.moe_act_q8_sums,
                shared_out,
                shared_gate,
                out_buf,
                1,
                in_dim,
                d_ff_local,
                k_used,
                alpha,
                limit,
                act_type,
            );
            true
        }
        (
            PackedMoeProj::U3Sliced {
                plane_b2: g_b2,
                plane_b1: g_b1,
                scales: g_sc,
                ..
            },
            PackedMoeProj::U3Sliced {
                plane_b2: u_b2,
                plane_b1: u_b1,
                scales: u_sc,
                ..
            },
            PackedMoeProj::U3Sliced {
                plane_b2: d_b2,
                plane_b1: d_b1,
                scales: d_sc,
                ..
            },
        ) if dev.has_fixed_plane_dim(32)
            && std::env::var_os("DUBU_MOE_S1_DP4A").is_some()
            && g_b2.len.is_multiple_of(4)
            && g_b1.len.is_multiple_of(4)
            && u_b2.len.is_multiple_of(4)
            && u_b1.len.is_multiple_of(4)
            && d_b2.len.is_multiple_of(4)
            && d_b1.len.is_multiple_of(4) =>
        {
            if let Some(prof) = moe_prof {
                let t1 = std::time::Instant::now();
                moe::moe_stage1_u3_sliced_dp4a_q8_1_blocksum(
                    dev,
                    g_b2,
                    g_b1,
                    g_sc,
                    u_b2,
                    u_b1,
                    u_sc,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    top_idx,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    1,
                    in_dim,
                    d_ff_local,
                    k_used,
                    alpha,
                    limit,
                    act_type,
                );
                let _ = dev.sync();
                prof.moe_s1_ms += t1.elapsed().as_secs_f64() * 1e3;
                let t2 = std::time::Instant::now();
                moe::moe_stage2_u3_sliced_q8_1_blocksum(
                    dev,
                    d_b2,
                    d_b1,
                    d_sc,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    top_idx,
                    top_w,
                    shared_out,
                    shared_gate,
                    out_buf,
                    1,
                    in_dim,
                    d_ff_local,
                    k_used,
                );
                let _ = dev.sync();
                prof.moe_s2_ms += t2.elapsed().as_secs_f64() * 1e3;
            } else {
                moe::moe_forward_u3_sliced_q8_1_blocksum(
                    dev,
                    g_b2,
                    g_b1,
                    g_sc,
                    u_b2,
                    u_b1,
                    u_sc,
                    d_b2,
                    d_b1,
                    d_sc,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    top_idx,
                    top_w,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    shared_out,
                    shared_gate,
                    out_buf,
                    1,
                    in_dim,
                    d_ff_local,
                    k_used,
                    alpha,
                    limit,
                    act_type,
                );
            }
            true
        }
        (
            PackedMoeProj::U2I8 {
                plane_b2: g_b2,
                scales: g_sc,
                ..
            },
            PackedMoeProj::U2I8 {
                plane_b2: u_b2,
                scales: u_sc,
                ..
            },
            PackedMoeProj::U2I8 {
                plane_b2: d_b2,
                scales: d_sc,
                ..
            },
        ) if dev.has_fixed_plane_dim(32)
            && std::env::var_os("DUBU_MOE_S1_DP4A").is_some()
            && g_b2.len.is_multiple_of(4)
            && u_b2.len.is_multiple_of(4)
            && d_b2.len.is_multiple_of(4) =>
        {
            if let Some(prof) = moe_prof {
                let t1 = std::time::Instant::now();
                moe::moe_stage1_u2_i8_dp4a_q8_1_blocksum(
                    dev,
                    g_b2,
                    g_sc,
                    u_b2,
                    u_sc,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    top_idx,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    1,
                    in_dim,
                    d_ff_local,
                    k_used,
                    alpha,
                    limit,
                    act_type,
                );
                let _ = dev.sync();
                prof.moe_s1_ms += t1.elapsed().as_secs_f64() * 1e3;
                let t2 = std::time::Instant::now();
                moe::moe_stage2_u2_i8_q8_1_blocksum(
                    dev,
                    d_b2,
                    d_sc,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    top_idx,
                    top_w,
                    shared_out,
                    shared_gate,
                    out_buf,
                    1,
                    in_dim,
                    d_ff_local,
                    k_used,
                );
                let _ = dev.sync();
                prof.moe_s2_ms += t2.elapsed().as_secs_f64() * 1e3;
            } else {
                moe::moe_forward_u2_i8_q8_1_blocksum(
                    dev,
                    g_b2,
                    g_sc,
                    u_b2,
                    u_sc,
                    d_b2,
                    d_sc,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    top_idx,
                    top_w,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    shared_out,
                    shared_gate,
                    out_buf,
                    1,
                    in_dim,
                    d_ff_local,
                    k_used,
                    alpha,
                    limit,
                    act_type,
                );
            }
            true
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_forward_packed_moe_exec(
    dev: &UmaDevice,
    gate: &PackedMoeProj,
    up: &PackedMoeProj,
    down: &PackedMoeProj,
    ffn_in: &GpuBuffer,
    out_buf: &GpuBuffer,
    batch: usize,
    in_dim: usize,
    d_ff_local: usize,
    k: usize,
    act_kind: u32,
    p0: f32,
    p1: f32,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    mut moe_prof: Option<&mut PackedMoeProf>,
    scratch: &mut ExecutionScratch,
) -> Result<bool> {
    if batch == 1
        && packed_moe_supports_b1_blocksum(dev, gate, up, down)
        && in_dim.is_multiple_of(32)
        && d_ff_local.is_multiple_of(32)
        && ffn_in.len.is_multiple_of(4)
        && scratch.x_q8_qs.len >= (in_dim / 4).next_multiple_of(4)
        && scratch.x_q8_scales.len >= in_dim / 32
        && scratch.x_q8_sums.len >= in_dim / 32
    {
        uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
            dev,
            ffn_in,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            in_dim,
        );
        if try_moe_forward_uma_b1_blocksum_prof(
            dev,
            gate,
            up,
            down,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            &scratch.q4_moe_top_idx,
            &scratch.q4_moe_top_w,
            shared_out,
            shared_gate,
            out_buf,
            scratch,
            in_dim,
            d_ff_local,
            k,
            p0,
            p1,
            act_kind,
            moe_prof.as_deref_mut(),
        ) {
            return Ok(true);
        }
    }
    if batch >= 2 {
        scratch.ensure_mm_moe_slot_out(dev, batch * k * in_dim);
    }
    if scratch.mm_normed_fwht.len < batch * in_dim {
        scratch.mm_normed_fwht = dev.empty_f32((batch * in_dim).next_power_of_two());
    }
    let (gate_staged, up_staged, down_staged, s1_top_idx, s2_top_idx, same_idx) =
        materialize_active_moe_trio(dev, gate, up, down, &scratch.q4_moe_top_idx, batch * k)?;
    let gate = &*gate_staged;
    let up = &*up_staged;
    let down = &*down_staged;
    let s1_top_idx = &*s1_top_idx;
    let s2_top_idx = &*s2_top_idx;
    if same_idx
        && let (
            PackedMoeProj::F32 { buf: g_f32, .. },
            PackedMoeProj::F32 { buf: u_f32, .. },
            PackedMoeProj::F32 { buf: d_f32, .. },
        ) = (gate, up, down)
    {
        moe::moe_forward_f32_packed_act(
            dev,
            g_f32,
            u_f32,
            d_f32,
            ffn_in,
            s1_top_idx,
            &scratch.q4_moe_top_w,
            &scratch.q4_moe_act,
            None,
            out_buf,
            batch,
            in_dim,
            d_ff_local,
            k,
            p0,
            p1,
            act_kind,
        );
        return Ok(false);
    }

    let stage1_needs_fwht = gate.expects_fwht_input() || up.expects_fwht_input();
    if stage1_needs_fwht {
        uma_quant_kernels::fwht_rows_block32(dev, ffn_in, &scratch.mm_normed_fwht, batch * in_dim);
    }
    let down_needs_fwht = down.expects_fwht_input();
    let n_slots = batch * k;
    let max_tiles = (n_slots / 16 + 512).min(n_slots).max(1);
    let tiles_opt = if scratch.mm_moe_tile_meta.len >= max_tiles * 34 {
        Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count))
    } else {
        None
    };
    let slot_opt_wmma = if batch >= 2 {
        Some(&scratch.mm_moe_slot_out)
    } else {
        None
    };
    if same_idx {
        match (gate, up, down) {
            (
                PackedMoeProj::U3Sliced {
                    plane_b2: g_b2,
                    plane_b1: g_b1,
                    scales: g_sc,
                    ..
                },
                PackedMoeProj::U3Sliced {
                    plane_b2: u_b2,
                    plane_b1: u_b1,
                    scales: u_sc,
                    ..
                },
                PackedMoeProj::U3Sliced {
                    plane_b2: d_b2,
                    plane_b1: d_b1,
                    scales: d_sc,
                    ..
                },
            ) => {
                if moe::moe_forward_u3_sliced_grouped_wmma(
                    dev,
                    g_b2,
                    g_b1,
                    g_sc,
                    u_b2,
                    u_b1,
                    u_sc,
                    d_b2,
                    d_b1,
                    d_sc,
                    &scratch.mm_normed_fwht,
                    s1_top_idx,
                    &scratch.q4_moe_top_w,
                    &scratch.q4_moe_act_rot,
                    None,
                    slot_opt_wmma,
                    tiles_opt,
                    out_buf,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    p0,
                    p1,
                    act_kind,
                ) {
                    return Ok(false);
                }
            }
            (
                PackedMoeProj::U2I8 {
                    plane_b2: g_b2,
                    scales: g_sc,
                    ..
                },
                PackedMoeProj::U2I8 {
                    plane_b2: u_b2,
                    scales: u_sc,
                    ..
                },
                PackedMoeProj::U2I8 {
                    plane_b2: d_b2,
                    scales: d_sc,
                    ..
                },
            ) => {
                if moe::moe_forward_u2_i8_grouped_wmma(
                    dev,
                    g_b2,
                    g_sc,
                    u_b2,
                    u_sc,
                    d_b2,
                    d_sc,
                    &scratch.mm_normed_fwht,
                    s1_top_idx,
                    &scratch.q4_moe_top_w,
                    &scratch.q4_moe_act_rot,
                    None,
                    slot_opt_wmma,
                    tiles_opt,
                    out_buf,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    p0,
                    p1,
                    act_kind,
                ) {
                    return Ok(false);
                }
            }
            (
                PackedMoeProj::Q8_0SoA {
                    qs: g_qs,
                    scales: g_sc,
                    qs_row_stride_u32: gu_qs_str,
                    scales_per_row_u32: gu_sc_str,
                    ..
                },
                PackedMoeProj::Q8_0SoA {
                    qs: u_qs,
                    scales: u_sc,
                    ..
                },
                PackedMoeProj::Q8_0SoA {
                    qs: d_qs,
                    scales: d_sc,
                    qs_row_stride_u32: dn_qs_str,
                    scales_per_row_u32: dn_sc_str,
                    ..
                },
            ) => {
                if moe::moe_forward_q8_0_soa_grouped_wmma(
                    dev,
                    g_qs,
                    g_sc,
                    u_qs,
                    u_sc,
                    d_qs,
                    d_sc,
                    ffn_in,
                    s1_top_idx,
                    &scratch.q4_moe_top_w,
                    &scratch.q4_moe_act,
                    None,
                    slot_opt_wmma,
                    tiles_opt,
                    out_buf,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    *gu_qs_str,
                    *gu_sc_str,
                    *dn_qs_str,
                    *dn_sc_str,
                    p0,
                    p1,
                    act_kind,
                ) {
                    return Ok(false);
                }
            }
            _ => {}
        }
    }

    let use_stage2_dp4a = batch == 1
        && dev.has_fixed_plane_dim(32)
        && dev.supports_native_dp4a
        && dev.supports_f16
        && in_dim.is_multiple_of(32)
        && d_ff_local.is_multiple_of(32)
        && matches!(
            (gate, up),
            (
                PackedMoeProj::U3Sliced { .. },
                PackedMoeProj::U3Sliced { .. }
            ) | (PackedMoeProj::U2I8 { .. }, PackedMoeProj::U2I8 { .. })
        )
        && match down {
            PackedMoeProj::U3Sliced {
                plane_b2, plane_b1, ..
            } => plane_b2.len.is_multiple_of(2) && plane_b1.len.is_multiple_of(2),
            PackedMoeProj::U2I8 { plane_b2, .. } => plane_b2.len.is_multiple_of(2),
            _ => false,
        }
        && std::env::var_os("DUBU_MOE_S2_FP32").is_none();

    if use_stage2_dp4a {
        let act_blocks = (k * (d_ff_local / 32)).max(1);
        let act_qs_words = (act_blocks * 8).next_multiple_of(4).max(4);
        ExecutionScratch::ensure_gpu_u32(dev, &mut scratch.q4_moe_act_qs, act_qs_words);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_moe_act_sc, act_blocks);
        ExecutionScratch::ensure_gpu_u32(dev, &mut scratch.moe_act_q8_sums, act_blocks);

        let t_s1 = moe_prof.as_ref().map(|_| std::time::Instant::now());
        match (gate, up) {
            (
                PackedMoeProj::U3Sliced {
                    plane_b2: g_b2,
                    plane_b1: g_b1,
                    scales: g_sc,
                    ..
                },
                PackedMoeProj::U3Sliced {
                    plane_b2: u_b2,
                    plane_b1: u_b1,
                    scales: u_sc,
                    ..
                },
            ) => {
                moe::moe_stage1_u3_sliced_act_q8_1_blocksum(
                    dev,
                    g_b2,
                    g_b1,
                    g_sc,
                    u_b2,
                    u_b1,
                    u_sc,
                    &scratch.mm_normed_fwht,
                    s1_top_idx,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    1,
                    in_dim,
                    d_ff_local,
                    k,
                    p0,
                    p1,
                    act_kind,
                );
            }
            (
                PackedMoeProj::U2I8 {
                    plane_b2: g_b2,
                    scales: g_sc,
                    ..
                },
                PackedMoeProj::U2I8 {
                    plane_b2: u_b2,
                    scales: u_sc,
                    ..
                },
            ) => {
                moe::moe_stage1_u2_i8_act_q8_1_blocksum(
                    dev,
                    g_b2,
                    g_sc,
                    u_b2,
                    u_sc,
                    &scratch.mm_normed_fwht,
                    s1_top_idx,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    1,
                    in_dim,
                    d_ff_local,
                    k,
                    p0,
                    p1,
                    act_kind,
                );
            }
            _ => unreachable!(),
        }
        if let (Some(prof), Some(t0)) = (moe_prof.as_deref_mut(), t_s1) {
            let _ = dev.sync();
            prof.moe_s1_ms += t0.elapsed().as_secs_f64() * 1e3;
        }

        let t_s2 = moe_prof.as_ref().map(|_| std::time::Instant::now());
        match down {
            PackedMoeProj::U3Sliced {
                plane_b2: d_b2,
                plane_b1: d_b1,
                scales: d_sc,
                ..
            } => {
                moe::moe_stage2_u3_sliced_q8_1_blocksum(
                    dev,
                    d_b2,
                    d_b1,
                    d_sc,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    s2_top_idx,
                    &scratch.q4_moe_top_w,
                    shared_out,
                    shared_gate,
                    out_buf,
                    1,
                    in_dim,
                    d_ff_local,
                    k,
                );
            }
            PackedMoeProj::U2I8 {
                plane_b2: d_b2,
                scales: d_sc,
                ..
            } => {
                moe::moe_stage2_u2_i8_q8_1_blocksum(
                    dev,
                    d_b2,
                    d_sc,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    s2_top_idx,
                    &scratch.q4_moe_top_w,
                    shared_out,
                    shared_gate,
                    out_buf,
                    1,
                    in_dim,
                    d_ff_local,
                    k,
                );
            }
            _ => unreachable!(),
        }
        if let (Some(prof), Some(t0)) = (moe_prof.as_deref_mut(), t_s2) {
            let _ = dev.sync();
            prof.moe_s2_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
        return Ok(true);
    }

    let t_s1 = moe_prof.as_ref().map(|_| std::time::Instant::now());
    match (gate, up) {
        (
            PackedMoeProj::UProg24 {
                plane_hi: g_hi,
                plane_lo: g_lo,
                scales: g_sc,
                ..
            },
            PackedMoeProj::UProg24 {
                plane_hi: u_hi,
                plane_lo: u_lo,
                scales: u_sc,
                ..
            },
        ) => {
            moe::moe_stage1_uprog24_act(
                dev,
                g_hi,
                g_lo,
                g_sc,
                u_hi,
                u_lo,
                u_sc,
                &scratch.mm_normed_fwht,
                s1_top_idx,
                tiles_opt,
                &scratch.q4_moe_act,
                if down_needs_fwht {
                    Some(&scratch.q4_moe_act_rot)
                } else {
                    None
                },
                batch,
                in_dim,
                d_ff_local,
                k,
                p0,
                p1,
                act_kind,
                false,
            );
        }
        (
            PackedMoeProj::Q8_0SoA {
                qs: g_qs,
                scales: g_sc,
                qs_row_stride_u32: g_qrs,
                scales_per_row_u32: g_spr,
                ..
            },
            PackedMoeProj::Q8_0SoA {
                qs: u_qs,
                scales: u_sc,
                ..
            },
        ) => {
            match act_kind {
                2 => moe::moe_stage1_q8_0_soa_f32_situ(
                    dev,
                    g_qs,
                    g_sc,
                    u_qs,
                    u_sc,
                    ffn_in,
                    s1_top_idx,
                    &scratch.q4_moe_act,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    *g_qrs,
                    *g_spr,
                    p0,
                    p1,
                ),
                3 => moe::moe_stage1_q8_0_soa_f32_clamped(
                    dev,
                    g_qs,
                    g_sc,
                    u_qs,
                    u_sc,
                    ffn_in,
                    s1_top_idx,
                    &scratch.q4_moe_act,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    *g_qrs,
                    *g_spr,
                    p1,
                ),
                _ => moe::moe_stage1_q8_0_soa_f32(
                    dev,
                    g_qs,
                    g_sc,
                    u_qs,
                    u_sc,
                    ffn_in,
                    s1_top_idx,
                    &scratch.q4_moe_act,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    *g_qrs,
                    *g_spr,
                ),
            }
            if down_needs_fwht {
                uma_quant_kernels::fwht_rows_block32(
                    dev,
                    &scratch.q4_moe_act,
                    &scratch.q4_moe_act_rot,
                    batch * k * d_ff_local,
                );
            }
        }
        (
            PackedMoeProj::U3Sliced {
                plane_b2: g_b2,
                plane_b1: g_b1,
                scales: g_sc,
                ..
            },
            PackedMoeProj::U3Sliced {
                plane_b2: u_b2,
                plane_b1: u_b1,
                scales: u_sc,
                ..
            },
        ) => {
            let fuse_rot = (batch == 1 && down_needs_fwht).then_some(&scratch.q4_moe_act_rot);
            moe::moe_stage1_u3_sliced_act(
                dev,
                g_b2,
                g_b1,
                g_sc,
                u_b2,
                u_b1,
                u_sc,
                &scratch.mm_normed_fwht,
                s1_top_idx,
                &scratch.q4_moe_act,
                fuse_rot,
                batch,
                in_dim,
                d_ff_local,
                k,
                p0,
                p1,
                act_kind,
            );
            if down_needs_fwht && fuse_rot.is_none() {
                uma_quant_kernels::fwht_rows_block32(
                    dev,
                    &scratch.q4_moe_act,
                    &scratch.q4_moe_act_rot,
                    batch * k * d_ff_local,
                );
            }
        }
        (
            PackedMoeProj::U2I8 {
                plane_b2: g_b2,
                scales: g_sc,
                ..
            },
            PackedMoeProj::U2I8 {
                plane_b2: u_b2,
                scales: u_sc,
                ..
            },
        ) => {
            let fuse_rot = (batch == 1 && down_needs_fwht).then_some(&scratch.q4_moe_act_rot);
            moe::moe_stage1_u2_i8_act(
                dev,
                g_b2,
                g_sc,
                u_b2,
                u_sc,
                &scratch.mm_normed_fwht,
                s1_top_idx,
                &scratch.q4_moe_act,
                fuse_rot,
                batch,
                in_dim,
                d_ff_local,
                k,
                p0,
                p1,
                act_kind,
            );
            if down_needs_fwht && fuse_rot.is_none() {
                uma_quant_kernels::fwht_rows_block32(
                    dev,
                    &scratch.q4_moe_act,
                    &scratch.q4_moe_act_rot,
                    batch * k * d_ff_local,
                );
            }
        }
        _ => {
            return Err(ModelError::Unsupported(
                "unsupported PackedMoeProj gate/up combination".to_owned(),
            ));
        }
    }
    if let (Some(prof), Some(t0)) = (moe_prof.as_deref_mut(), t_s1) {
        let _ = dev.sync();
        prof.moe_s1_ms += t0.elapsed().as_secs_f64() * 1e3;
    }

    let slot_opt = if batch >= 2 {
        Some(&scratch.mm_moe_slot_out)
    } else {
        None
    };
    let s2_act = if down_needs_fwht {
        &scratch.q4_moe_act_rot
    } else {
        &scratch.q4_moe_act
    };
    let t_s2 = moe_prof.as_ref().map(|_| std::time::Instant::now());
    let fused_shared = match down {
        PackedMoeProj::UProg24 {
            plane_hi: d_hi,
            plane_lo: d_lo,
            scales: d_sc,
            ..
        } => {
            let can_fuse_shared = batch == 1 && shared_gate.is_none() && shared_out.is_some();
            moe::moe_stage2_uprog24_ex(
                dev,
                d_hi,
                d_lo,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                if can_fuse_shared { shared_out } else { None },
                slot_opt,
                tiles_opt,
                out_buf,
                batch,
                in_dim,
                d_ff_local,
                k,
                false,
            );
            can_fuse_shared
        }
        PackedMoeProj::Q8_0SoA {
            qs: d_qs,
            scales: d_sc,
            qs_row_stride_u32: d_qrs,
            scales_per_row_u32: d_spr,
            ..
        } => {
            moe::moe_stage2_q8_0_soa_f32(
                dev,
                d_qs,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                out_buf,
                batch,
                in_dim,
                d_ff_local,
                k,
                *d_qrs,
                *d_spr,
            );
            false
        }
        PackedMoeProj::U3Sliced {
            plane_b2: d_b2,
            plane_b1: d_b1,
            scales: d_sc,
            ..
        } => {
            let can_fuse_shared = batch == 1 && shared_out.is_some();
            moe::moe_stage2_u3_sliced_splitk(
                dev,
                d_b2,
                d_b1,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                if can_fuse_shared { shared_out } else { None },
                if can_fuse_shared { shared_gate } else { None },
                &scratch.partial_scratch,
                out_buf,
                batch,
                in_dim,
                d_ff_local,
                k,
                0,
            );
            can_fuse_shared
        }
        PackedMoeProj::U2I8 {
            plane_b2: d_b2,
            scales: d_sc,
            ..
        } => {
            let can_fuse_shared = batch == 1 && shared_out.is_some();
            moe::moe_stage2_u2_i8_splitk(
                dev,
                d_b2,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                if can_fuse_shared { shared_out } else { None },
                if can_fuse_shared { shared_gate } else { None },
                &scratch.partial_scratch,
                out_buf,
                batch,
                in_dim,
                d_ff_local,
                k,
                0,
            );
            can_fuse_shared
        }
        _ => {
            return Err(ModelError::Unsupported(
                "unsupported PackedMoeProj down projection".to_owned(),
            ));
        }
    };
    if let (Some(prof), Some(t0)) = (moe_prof, t_s2) {
        let _ = dev.sync();
        prof.moe_s2_ms += t0.elapsed().as_secs_f64() * 1e3;
    }
    Ok(fused_shared)
}

// ---------- Rolling N-Gram Hash (Qwen 4 PLE & DeepSeek V4.1 Engram) ----------

pub fn compute_ngram_hash_indices(
    prev_history: &[u32],
    batch_tokens: &[u32],
    token_map: Option<&[i32]>,
    ngram_size: usize,
    n_heads: usize,
    heads_per_ngram: usize,
    multipliers: &[u64],
    vocab_sizes: &[u64],
    offsets: &[u64],
    eos_token: u32,
) -> Vec<u32> {
    let map_tok = |t: u32| -> u32 {
        if let Some(m) = token_map
            && let Some(&mapped) = m.get(t as usize)
            && mapped >= 0
        {
            return mapped as u32;
        }
        t
    };

    let mut full: Vec<u32> = prev_history.iter().map(|&t| map_tok(t)).collect();
    let base_idx = full.len();
    full.extend(batch_tokens.iter().map(|&t| map_tok(t)));
    let eos = map_tok(eos_token);

    let mut out = Vec::with_capacity(batch_tokens.len() * n_heads);
    for b in 0..batch_tokens.len() {
        let pos = base_idx + b;
        let mut ctx = vec![eos as u64; ngram_size];
        ctx[0] = full[pos] as u64;
        let mut cut = false;
        for s in 1..ngram_size {
            if pos < s {
                cut = true;
            }
            let t = if cut { eos } else { full[pos - s] };
            if t == eos {
                cut = true;
            }
            ctx[s] = if cut { eos as u64 } else { t as u64 };
        }

        for n in 2..=ngram_size {
            let mut mixed = ctx[0].wrapping_mul(multipliers[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(multipliers[j]);
            }
            let base_h = (n - 2) * heads_per_ngram;
            for g in 0..heads_per_ngram {
                let h_i = base_h + g;
                if h_i < n_heads {
                    let v = vocab_sizes.get(h_i).copied().unwrap_or(1).max(1);
                    let off = offsets.get(h_i).copied().unwrap_or(0);
                    out.push(((mixed % v) + off) as u32);
                }
            }
        }
    }
    out
}

// ---------- CPU Reference Loaders & Primitives ----------

pub fn cpu_load_matrix(gguf: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let info = gguf.tensor_info(name)?;
    let (rows, cols) = info.matrix_shape()?;
    cpu_dequant_slice(
        info.ggml_type.to_dtype()?,
        gguf.tensor_bytes(name)?,
        rows,
        cols,
    )
}

pub fn cpu_load_opt_matrix(gguf: &GgufFile, name: &str) -> Result<Option<Vec<f32>>> {
    if gguf.tensors.contains_key(name) {
        Ok(Some(cpu_load_matrix(gguf, name)?))
    } else {
        Ok(None)
    }
}

pub fn cpu_load_vec_any(gguf: &GgufFile, names: &[&str]) -> Result<Vec<f32>> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            return read_f32_vector(gguf, name);
        }
    }
    Err(ModelError::Unsupported(format!(
        "missing tensor (tried: {})",
        names.join(", ")
    )))
}

pub fn cpu_load_opt_vec_any(gguf: &GgufFile, names: &[&str]) -> Result<Option<Vec<f32>>> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            return Ok(Some(read_f32_vector(gguf, name)?));
        }
    }
    Ok(None)
}

pub fn cpu_load_opt_matrix_any(gguf: &GgufFile, names: &[&str]) -> Result<Option<Vec<f32>>> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            return cpu_load_opt_matrix(gguf, name);
        }
    }
    Ok(None)
}

pub fn cpu_load_3d_slices(gguf: &GgufFile, name: &str) -> Result<Vec<Vec<f32>>> {
    let info = gguf.tensor_info(name)?;
    let (slices, rows, cols) = info.shape_3d()?;
    let dt = info.ggml_type.to_dtype()?;
    let mut out = Vec::with_capacity(slices);
    for s in 0..slices {
        let raw = gguf.tensor_3d_slice_bytes(name, s)?;
        out.push(cpu_dequant_slice(dt, raw, rows, cols)?);
    }
    Ok(out)
}

pub fn cpu_dequant_slice(dtype: DType, raw: &[u8], rows: usize, cols: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; rows * cols];
    match dtype {
        DType::F32 => {
            for (i, c) in raw[..rows * cols * 4].as_chunks::<4>().0.iter().enumerate() {
                out[i] = f32::from_le_bytes(*c);
            }
        }
        DType::F16 => {
            for (i, c) in raw[..rows * cols * 2].as_chunks::<2>().0.iter().enumerate() {
                out[i] = f16::from_le_bytes(*c).to_f32();
            }
        }
        DType::BF16 => {
            for (i, c) in raw[..rows * cols * 2].as_chunks::<2>().0.iter().enumerate() {
                out[i] = bf16::from_le_bytes(*c).to_f32();
            }
        }
        other => {
            let rb = other.row_bytes(cols)?;
            for r in 0..rows {
                dubu_core::dequantize_row(
                    other,
                    &raw[r * rb..(r + 1) * rb],
                    &mut out[r * cols..(r + 1) * cols],
                )?;
            }
        }
    }
    Ok(out)
}

pub struct CpuExpert {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

pub enum CpuFrontierFfn {
    Dense {
        gate: Vec<f32>,
        up: Vec<f32>,
        down: Vec<f32>,
        inter: usize,
    },
    Moe {
        router: Vec<f32>,
        exp_probs_b: Option<Vec<f32>>,
        experts: Vec<CpuExpert>,
        inter: usize,
        shared_gate: Option<Vec<f32>>,
        shared_up: Option<Vec<f32>>,
        shared_down: Option<Vec<f32>>,
        shared_gate_inp: Option<Vec<f32>>,
        shared_inter: usize,
    },
}

pub fn cpu_load_frontier_ffn(
    gguf: &GgufFile,
    l: usize,
    cfg: &ModelConfig,
) -> Result<CpuFrontierFfn> {
    let h = cfg.hidden_size;
    let is_dense = cfg.n_experts == 0 || l < cfg.frontier.n_layer_dense_lead;
    if is_dense {
        let gate_name = format!("blk.{l}.ffn_gate.weight");
        let (inter, _) = gguf.tensor_info(&gate_name)?.matrix_shape()?;
        return Ok(CpuFrontierFfn::Dense {
            gate: cpu_load_matrix(gguf, &gate_name)?,
            up: cpu_load_matrix(gguf, &format!("blk.{l}.ffn_up.weight"))?,
            down: cpu_load_matrix(gguf, &format!("blk.{l}.ffn_down.weight"))?,
            inter,
        });
    }
    let router = cpu_load_matrix(gguf, &format!("blk.{l}.ffn_gate_inp.weight"))?;
    let exp_probs_b = load_opt_host_vec(gguf, &format!("blk.{l}.exp_probs_b.bias"))?
        .or(load_opt_host_vec(
            gguf,
            &format!("blk.{l}.ffn_exp_probs_b"),
        )?)
        .or(load_opt_host_vec(
            gguf,
            &format!("blk.{l}.ffn_exp_probs_b.weight"),
        )?);

    let mut experts = Vec::with_capacity(cfg.n_experts);
    let inter: usize;
    let gate_up_3d = format!("blk.{l}.ffn_gate_up_exps.weight");
    let gate_3d = format!("blk.{l}.ffn_gate_exps.weight");
    let up_3d = format!("blk.{l}.ffn_up_exps.weight");
    let down_3d = format!("blk.{l}.ffn_down_exps.weight");

    if gguf.tensors.contains_key(&gate_up_3d) && gguf.tensors.contains_key(&down_3d) {
        let gu_info = gguf.tensor_info(&gate_up_3d)?;
        let (slices, total_rows, cols) = gu_info.shape_3d()?;
        inter = total_rows / 2;
        let down_info = gguf.tensor_info(&down_3d)?;
        let (_, dr, dc) = down_info.shape_3d()?;
        for e in 0..slices.min(cfg.n_experts) {
            let gu_raw = gguf.tensor_3d_slice_bytes(&gate_up_3d, e)?;
            let hb = gu_raw.len() / 2;
            let dt = gu_info.ggml_type.to_dtype()?;
            experts.push(CpuExpert {
                gate: cpu_dequant_slice(dt, &gu_raw[..hb], inter, cols)?,
                up: cpu_dequant_slice(dt, &gu_raw[hb..], inter, cols)?,
                down: cpu_dequant_slice(
                    down_info.ggml_type.to_dtype()?,
                    gguf.tensor_3d_slice_bytes(&down_3d, e)?,
                    dr,
                    dc,
                )?,
            });
        }
    } else if gguf.tensors.contains_key(&gate_3d) {
        let info = gguf.tensor_info(&gate_3d)?;
        inter = info.shape_3d()?.1;
        let gates = cpu_load_3d_slices(gguf, &gate_3d)?;
        let ups = cpu_load_3d_slices(gguf, &up_3d)?;
        let downs = cpu_load_3d_slices(gguf, &down_3d)?;
        for ((g, u), d) in gates.into_iter().zip(ups).zip(downs) {
            experts.push(CpuExpert {
                gate: g,
                up: u,
                down: d,
            });
        }
    } else {
        let (r, _) = gguf
            .tensor_info(&format!("blk.{l}.ffn_gate.0.weight"))?
            .matrix_shape()?;
        inter = r;
        for e in 0..cfg.n_experts {
            experts.push(CpuExpert {
                gate: cpu_load_matrix(gguf, &format!("blk.{l}.ffn_gate.{e}.weight"))?,
                up: cpu_load_matrix(gguf, &format!("blk.{l}.ffn_up.{e}.weight"))?,
                down: cpu_load_matrix(gguf, &format!("blk.{l}.ffn_down.{e}.weight"))?,
            });
        }
    }
    let shared_gate = cpu_load_opt_matrix(gguf, &format!("blk.{l}.ffn_gate_shexp.weight"))?;
    let shared_up = cpu_load_opt_matrix(gguf, &format!("blk.{l}.ffn_up_shexp.weight"))?;
    let shared_down = cpu_load_opt_matrix(gguf, &format!("blk.{l}.ffn_down_shexp.weight"))?;
    let shared_gate_inp = cpu_load_opt_matrix(gguf, &format!("blk.{l}.ffn_gate_inp_shexp.weight"))?;
    let shared_inter = shared_gate
        .as_ref()
        .map(|g| g.len() / h)
        .unwrap_or(cfg.frontier.shared_intermediate_size);

    Ok(CpuFrontierFfn::Moe {
        router,
        exp_probs_b,
        experts,
        inter,
        shared_gate,
        shared_up,
        shared_down,
        shared_gate_inp,
        shared_inter,
    })
}

pub fn cpu_matmul(a: &[f32], b: &[f32], batch: usize, rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * rows];
    for t in 0..batch {
        let xr = &a[t * cols..(t + 1) * cols];
        for r in 0..rows {
            let wr = &b[r * cols..(r + 1) * cols];
            out[t * rows + r] = xr.iter().zip(wr.iter()).map(|(x, w)| x * w).sum();
        }
    }
    out
}

pub fn cpu_rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    x.iter().zip(w.iter()).map(|(&a, &b)| a * inv * b).collect()
}

pub fn cpu_rms_norm_no_weight(x: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    x.iter().map(|&a| a * inv).collect()
}

pub fn cpu_l2_norm(x: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss + eps).sqrt();
    x.iter().map(|&a| a * inv).collect()
}

pub fn cpu_l2_clip(x: &[f32], scale: Option<&[f32]>, thresh: f32, eps: f32) -> Vec<f32> {
    let norm = (x.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
    let c = (thresh / norm).min(1.0);
    x.iter()
        .enumerate()
        .map(|(i, &v)| v * scale.map(|s| s[i]).unwrap_or(1.0) * c)
        .collect()
}

pub fn cpu_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn cpu_gelu_tanh(g: f32) -> f32 {
    let t = (0.797_884_6_f32 * (g + 0.044715 * g * g * g)).tanh();
    0.5 * g * (1.0 + t)
}

pub fn cpu_apply_ffn_act(cfg: &ModelConfig, gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| match cfg.frontier.ffn_activation {
            FfnActivation::SwiGlu => (g * cpu_sigmoid(g)) * u,
            FfnActivation::GeGlu => cpu_gelu_tanh(g) * u,
            FfnActivation::SwiGluOai => {
                let lim = cfg.frontier.swiglu_oai_limit;
                let a = cfg.frontier.swiglu_oai_alpha;
                let gc = g.min(lim);
                let uc = u.clamp(-lim, lim);
                gc * cpu_sigmoid(a * gc) * (uc + 1.0)
            }
            FfnActivation::SiTu => {
                let b = cfg.frontier.inkling2.situ_beta;
                let lb = cfg.frontier.inkling2.situ_linear_beta;
                let act = b * (g / b).tanh() * cpu_sigmoid(g);
                let uu = if lb > 0.0 { lb * (u / lb).tanh() } else { u };
                act * uu
            }
            FfnActivation::SwiGluClamped => {
                let lim = cfg.frontier.swiglu_clamp_limit;
                let gc = g.min(lim);
                let uc = u.clamp(-lim, lim);
                (gc * cpu_sigmoid(gc)) * uc
            }
            FfnActivation::ReluSqrClamped => {
                let lim = cfg.frontier.nemochonk.relu_sqr_limit;
                if u <= 0.0 {
                    0.0
                } else {
                    let c = lim * (u / lim).tanh();
                    c * c
                }
            }
        })
        .collect()
}

pub fn cpu_forward_ffn(
    cfg: &ModelConfig,
    ffn: &CpuFrontierFfn,
    inp: &[f32],
    router_inp: Option<&[f32]>,
    batch: usize,
) -> Vec<f32> {
    let h = cfg.hidden_size;
    match ffn {
        CpuFrontierFfn::Dense {
            gate,
            up,
            down,
            inter,
        } => {
            let g = cpu_matmul(inp, gate, batch, *inter, h);
            let u = cpu_matmul(inp, up, batch, *inter, h);
            let act = cpu_apply_ffn_act(cfg, &g, &u);
            cpu_matmul(&act, down, batch, h, *inter)
        }
        CpuFrontierFfn::Moe {
            router,
            exp_probs_b,
            experts,
            inter,
            shared_gate,
            shared_up,
            shared_down,
            shared_gate_inp,
            shared_inter,
        } => {
            let n_exp = experts.len();
            let k_used = cfg.n_experts_used.min(n_exp).max(1);
            let r_src = router_inp.unwrap_or(inp);
            let mut out = vec![0.0f32; batch * h];
            for t in 0..batch {
                let x_row = &inp[t * h..(t + 1) * h];
                let r_row = &r_src[t * h..(t + 1) * h];
                let logits = cpu_matmul(r_row, router, 1, n_exp, h);
                let weights: Vec<f32> = if cfg.arch == crate::config::ModelArch::DeepSeekV41
                    && cfg.frontier.deepseek41.scoring_func == "sqrtsoftplus"
                {
                    logits
                        .iter()
                        .map(|&v| (v.max(0.0) + (-v.abs()).exp().ln_1p()).sqrt())
                        .collect()
                } else if cfg.frontier.expert_gating_sigmoid {
                    logits.iter().map(|&v| cpu_sigmoid(v)).collect()
                } else {
                    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let ex: Vec<f32> = logits.iter().map(|&v| (v - mx).exp()).collect();
                    let sm: f32 = ex.iter().sum();
                    ex.into_iter().map(|v| v / sm).collect()
                };
                let mut scored: Vec<(usize, f32)> = (0..n_exp)
                    .map(|i| {
                        (
                            i,
                            weights[i] + exp_probs_b.as_ref().map(|b| b[i]).unwrap_or(0.0),
                        )
                    })
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                let sel: Vec<(usize, f32)> = scored[..k_used]
                    .iter()
                    .map(|&(id, _)| (id, weights[id]))
                    .collect();
                let sum_w: f32 = sel.iter().map(|&(_, w)| w).sum();
                let scale = cfg.frontier.expert_weights_scale;

                for (ex_id, w) in sel {
                    let eff_w = if cfg.frontier.expert_weights_norm && k_used > 1 {
                        (w / sum_w.max(1e-9)) * scale
                    } else {
                        w * scale
                    };
                    let ex = &experts[ex_id];
                    let g = cpu_matmul(x_row, &ex.gate, 1, *inter, h);
                    let u = cpu_matmul(x_row, &ex.up, 1, *inter, h);
                    let act = cpu_apply_ffn_act(cfg, &g, &u);
                    let y = cpu_matmul(&act, &ex.down, 1, h, *inter);
                    for d in 0..h {
                        out[t * h + d] += eff_w * y[d];
                    }
                }

                if let (Some(sg), Some(su), Some(sd)) = (shared_gate, shared_up, shared_down) {
                    let g = cpu_matmul(x_row, sg, 1, *shared_inter, h);
                    let u = cpu_matmul(x_row, su, 1, *shared_inter, h);
                    let act: Vec<f32> = g
                        .iter()
                        .zip(u.iter())
                        .map(|(&gv, &uv)| gv * cpu_sigmoid(gv) * uv)
                        .collect();
                    let y = cpu_matmul(&act, sd, 1, h, *shared_inter);
                    let gs = if let Some(gi) = shared_gate_inp {
                        cpu_sigmoid(cpu_matmul(x_row, gi, 1, 1, h)[0])
                    } else {
                        1.0
                    };
                    for d in 0..h {
                        out[t * h + d] += gs * y[d];
                    }
                }
            }
            out
        }
    }
}

pub fn cpu_rope_ex(
    v: &mut [f32],
    pos: usize,
    rot_dim: usize,
    rope_offset: usize,
    theta: f32,
    neox: bool,
    inverse: bool,
    custom_freqs: Option<&[f32]>,
) {
    if rot_dim < 2 {
        return;
    }
    let slice = &mut v[rope_offset..rope_offset + rot_dim];
    let half = rot_dim / 2;
    for pair_idx in 0..half {
        let base_freq = theta.powf(-2.0 * (pair_idx as f32) / (rot_dim as f32));
        let inv_freq = if let Some(freqs) = custom_freqs {
            let ff = freqs[pair_idx];
            if !ff.is_finite() || ff > 1.0e20 {
                0.0
            } else {
                base_freq / ff
            }
        } else {
            base_freq
        };
        let angle = (pos as f32) * inv_freq;
        let cos_a = angle.cos();
        let sin_a = if inverse { -angle.sin() } else { angle.sin() };
        let (i0, i1) = if neox {
            (pair_idx, pair_idx + half)
        } else {
            (pair_idx * 2, pair_idx * 2 + 1)
        };
        let x0 = slice[i0];
        let x1 = slice[i1];
        slice[i0] = x0 * cos_a - x1 * sin_a;
        slice[i1] = x0 * sin_a + x1 * cos_a;
    }
}

/// 3D packed MoE projection tensor (`[n_experts, rows_per_expert, cols]`) stored in a single GPU allocation.
#[allow(clippy::large_enum_variant)]
pub enum PackedMoeProj {
    Q8_0SoA {
        qs: GpuBuffer,
        scales: GpuBuffer,
        n_experts: usize,
        rows_per_expert: usize,
        cols: usize,
        qs_row_stride_u32: usize,
        scales_per_row_u32: usize,
    },
    F32 {
        buf: GpuBuffer,
        n_experts: usize,
        rows_per_expert: usize,
        cols: usize,
    },
    UProg24 {
        plane_hi: GpuBuffer,
        plane_lo: GpuBuffer,
        scales: GpuBuffer,
        n_experts: usize,
        rows_per_expert: usize,
        cols: usize,
        padded_rows: usize,
    },
    U3Sliced {
        plane_b2: GpuBuffer,
        plane_b1: GpuBuffer,
        scales: GpuBuffer,
        n_experts: usize,
        rows_per_expert: usize,
        cols: usize,
        padded_rows: usize,
    },
    U2I8 {
        plane_b2: GpuBuffer,
        scales: GpuBuffer,
        n_experts: usize,
        rows_per_expert: usize,
        cols: usize,
        padded_rows: usize,
    },
    GgmlRaw {
        raw_u32: GpuBuffer,
        dtype: DType,
        n_experts: usize,
        rows_per_expert: usize,
        cols: usize,
    },
    /// 3D MoE projection spilled to Host RAM outside WDDM's GPU heap cap.
    /// Only the active experts routed in the current batch are gathered and staged per layer.
    HostSpilled(Box<HostSpilledMoeProj>),
}

/// Layout tag describing plane buffers in [`HostSpilledMoeProj`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostMoeLayout {
    Q8_0SoA {
        qs_row_stride_u32: usize,
        scales_per_row_u32: usize,
    },
    F32,
    UProg24,
    U3Sliced,
    U2I8,
    GgmlRaw {
        dtype: DType,
    },
}

impl HostMoeLayout {
    pub fn expects_fwht_input(self) -> bool {
        matches!(self, Self::UProg24 | Self::U3Sliced | Self::U2I8)
    }
}

/// Host-RAM-backed 3D MoE projection planes (`[n_experts, rows_per_expert, cols]`).
#[derive(Debug, Clone)]
pub struct HostSpilledMoeProj {
    pub layout: HostMoeLayout,
    pub n_experts: usize,
    pub rows_per_expert: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub planes: Vec<Vec<u8>>,
}

impl HostSpilledMoeProj {
    pub fn host_bytes(&self) -> u64 {
        self.planes.iter().map(|p| p.len() as u64).sum()
    }

    fn build_gpu_proj(
        &self,
        dev: &UmaDevice,
        base_slot: usize,
        plane_slices: &[&[u8]],
        eff_n_experts: usize,
    ) -> PackedMoeProj {
        let mut bufs: Vec<GpuBuffer> = plane_slices
            .iter()
            .enumerate()
            .map(|(i, p)| dev.stage_u32_bytes(base_slot + i, p))
            .collect();
        let mut next = || bufs.remove(0);
        let n_experts = eff_n_experts;
        let rows_per_expert = self.rows_per_expert;
        let cols = self.cols;
        let padded_rows = self.padded_rows;
        match self.layout {
            HostMoeLayout::Q8_0SoA {
                qs_row_stride_u32,
                scales_per_row_u32,
            } => PackedMoeProj::Q8_0SoA {
                qs: next(),
                scales: next(),
                n_experts,
                rows_per_expert,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
            },
            HostMoeLayout::F32 => PackedMoeProj::F32 {
                buf: next(),
                n_experts,
                rows_per_expert,
                cols,
            },
            HostMoeLayout::UProg24 => PackedMoeProj::UProg24 {
                plane_hi: next(),
                plane_lo: next(),
                scales: next(),
                n_experts,
                rows_per_expert,
                cols,
                padded_rows,
            },
            HostMoeLayout::U3Sliced => PackedMoeProj::U3Sliced {
                plane_b2: next(),
                plane_b1: next(),
                scales: next(),
                n_experts,
                rows_per_expert,
                cols,
                padded_rows,
            },
            HostMoeLayout::U2I8 => PackedMoeProj::U2I8 {
                plane_b2: next(),
                scales: next(),
                n_experts,
                rows_per_expert,
                cols,
                padded_rows,
            },
            HostMoeLayout::GgmlRaw { dtype } => PackedMoeProj::GgmlRaw {
                raw_u32: next(),
                dtype,
                n_experts,
                rows_per_expert,
                cols,
            },
        }
    }

    pub fn materialize_full(&self, dev: &UmaDevice, base_slot: usize) -> PackedMoeProj {
        let slices: Vec<&[u8]> = self.planes.iter().map(Vec::as_slice).collect();
        self.build_gpu_proj(dev, base_slot, &slices, self.n_experts)
    }

    pub fn materialize_experts(
        &self,
        dev: &UmaDevice,
        base_slot: usize,
        unique_experts: &[u32],
    ) -> PackedMoeProj {
        let ne = self.n_experts.max(1);
        let eff_experts = if unique_experts.is_empty() {
            &[0u32][..]
        } else {
            unique_experts
        };
        let gathered: Vec<Vec<u8>> = self
            .planes
            .iter()
            .map(|p| {
                let exp_stride = p.len() / ne;
                let mut out = Vec::with_capacity(eff_experts.len() * exp_stride);
                for &e in eff_experts {
                    let idx = (e as usize).min(ne - 1);
                    out.extend_from_slice(&p[idx * exp_stride..(idx + 1) * exp_stride]);
                }
                out
            })
            .collect();
        let slices: Vec<&[u8]> = gathered.iter().map(Vec::as_slice).collect();
        self.build_gpu_proj(dev, base_slot, &slices, eff_experts.len())
    }
}

pub enum StagedMoeProj<'a> {
    Borrowed(&'a PackedMoeProj),
    Owned(Box<PackedMoeProj>),
}

impl core::ops::Deref for StagedMoeProj<'_> {
    type Target = PackedMoeProj;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(p) => p,
            Self::Owned(p) => p,
        }
    }
}

pub enum StagedGpuBuf<'a> {
    Borrowed(&'a GpuBuffer),
    Owned(GpuBuffer),
}

impl core::ops::Deref for StagedGpuBuf<'_> {
    type Target = GpuBuffer;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(b) => b,
            Self::Owned(b) => b,
        }
    }
}

/// Materialize any `HostSpilled` MoE projections for a layer by gathering ONLY the active experts
/// referenced in `top_idx_gpu[..n_slots]` into reusable GPU staging slots (`4..15`).
///
/// Returns `(gate, up, down, stage1_top_idx, stage2_top_idx, s1_s2_same_idx)`.
/// Fast path when no projection is spilled: zero GPU readbacks and zero staging writes.
pub(crate) fn materialize_active_moe_trio<'a>(
    dev: &UmaDevice,
    gate: &'a PackedMoeProj,
    up: &'a PackedMoeProj,
    down: &'a PackedMoeProj,
    top_idx_gpu: &'a GpuBuffer,
    n_slots: usize,
) -> Result<(
    StagedMoeProj<'a>,
    StagedMoeProj<'a>,
    StagedMoeProj<'a>,
    StagedGpuBuf<'a>,
    StagedGpuBuf<'a>,
    bool,
)> {
    let g_sp = gate.is_host_spilled();
    let u_sp = up.is_host_spilled();
    let d_sp = down.is_host_spilled();
    if !g_sp && !u_sp && !d_sp {
        return Ok((
            StagedMoeProj::Borrowed(gate),
            StagedMoeProj::Borrowed(up),
            StagedMoeProj::Borrowed(down),
            StagedGpuBuf::Borrowed(top_idx_gpu),
            StagedGpuBuf::Borrowed(top_idx_gpu),
            true,
        ));
    }

    let raw_idx = dev
        .read_u32(top_idx_gpu)
        .map_err(|e| ModelError::Unsupported(format!("read MoE top_idx for staging: {e}")))?;
    let active_slots = n_slots.min(raw_idx.len());
    let ne = gate
        .n_experts()
        .max(up.n_experts())
        .max(down.n_experts())
        .max(1);
    let mut unique: Vec<u32> = raw_idx[..active_slots]
        .iter()
        .map(|&e| e.min((ne - 1) as u32))
        .collect();
    unique.sort_unstable();
    unique.dedup();
    if unique.is_empty() {
        unique.push(0);
    }

    let mut remapped = vec![0u32; raw_idx.len()];
    for (slot, &orig) in raw_idx[..active_slots].iter().enumerate() {
        let clamped = orig.min((ne - 1) as u32);
        let compact = unique
            .binary_search(&clamped)
            .expect("clamped expert present in unique list") as u32;
        remapped[slot] = compact;
    }

    let (gate_out, up_out, s1_idx, s1_remapped_buf) = match (gate, up) {
        (PackedMoeProj::HostSpilled(gh), PackedMoeProj::HostSpilled(uh)) => {
            let g_gpu = gh.materialize_experts(dev, 4, &unique);
            let u_gpu = uh.materialize_experts(dev, 7, &unique);
            let idx_buf = dev.stage_u32_bytes(13, bytemuck::cast_slice(&remapped));
            (
                StagedMoeProj::Owned(Box::new(g_gpu)),
                StagedMoeProj::Owned(Box::new(u_gpu)),
                StagedGpuBuf::Owned(idx_buf.clone()),
                Some(idx_buf),
            )
        }
        (PackedMoeProj::HostSpilled(gh), _) => (
            StagedMoeProj::Owned(Box::new(gh.materialize_full(dev, 4))),
            StagedMoeProj::Borrowed(up),
            StagedGpuBuf::Borrowed(top_idx_gpu),
            None,
        ),
        (_, PackedMoeProj::HostSpilled(uh)) => (
            StagedMoeProj::Borrowed(gate),
            StagedMoeProj::Owned(Box::new(uh.materialize_full(dev, 7))),
            StagedGpuBuf::Borrowed(top_idx_gpu),
            None,
        ),
        _ => (
            StagedMoeProj::Borrowed(gate),
            StagedMoeProj::Borrowed(up),
            StagedGpuBuf::Borrowed(top_idx_gpu),
            None,
        ),
    };

    let (down_out, s2_idx, same_idx) = match down {
        PackedMoeProj::HostSpilled(dh) => {
            if s1_remapped_buf.is_none() && matches!(dh.layout, HostMoeLayout::F32) {
                (
                    StagedMoeProj::Owned(Box::new(dh.materialize_full(dev, 10))),
                    StagedGpuBuf::Borrowed(top_idx_gpu),
                    true,
                )
            } else {
                let d_gpu = dh.materialize_experts(dev, 10, &unique);
                let (idx_buf, same) = match s1_remapped_buf {
                    Some(buf) => (buf, true),
                    None => (
                        dev.stage_u32_bytes(14, bytemuck::cast_slice(&remapped)),
                        false,
                    ),
                };
                (
                    StagedMoeProj::Owned(Box::new(d_gpu)),
                    StagedGpuBuf::Owned(idx_buf),
                    same,
                )
            }
        }
        _ => (
            StagedMoeProj::Borrowed(down),
            StagedGpuBuf::Borrowed(top_idx_gpu),
            s1_remapped_buf.is_none(),
        ),
    };

    Ok((gate_out, up_out, down_out, s1_idx, s2_idx, same_idx))
}

impl PackedMoeProj {
    pub fn is_host_spilled(&self) -> bool {
        matches!(self, Self::HostSpilled(_))
    }

    pub fn expects_fwht_input(&self) -> bool {
        match self {
            Self::HostSpilled(h) => h.layout.expects_fwht_input(),
            _ => matches!(
                self,
                Self::UProg24 { .. } | Self::U3Sliced { .. } | Self::U2I8 { .. }
            ),
        }
    }

    pub fn n_experts(&self) -> usize {
        match self {
            Self::Q8_0SoA { n_experts, .. }
            | Self::F32 { n_experts, .. }
            | Self::UProg24 { n_experts, .. }
            | Self::U3Sliced { n_experts, .. }
            | Self::U2I8 { n_experts, .. }
            | Self::GgmlRaw { n_experts, .. } => *n_experts,
            Self::HostSpilled(h) => h.n_experts,
        }
    }

    pub fn rows_per_expert(&self) -> usize {
        match self {
            Self::Q8_0SoA {
                rows_per_expert, ..
            }
            | Self::F32 {
                rows_per_expert, ..
            }
            | Self::UProg24 {
                rows_per_expert, ..
            }
            | Self::U3Sliced {
                rows_per_expert, ..
            }
            | Self::U2I8 {
                rows_per_expert, ..
            }
            | Self::GgmlRaw {
                rows_per_expert, ..
            } => *rows_per_expert,
            Self::HostSpilled(h) => h.rows_per_expert,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::Q8_0SoA { cols, .. }
            | Self::F32 { cols, .. }
            | Self::UProg24 { cols, .. }
            | Self::U3Sliced { cols, .. }
            | Self::U2I8 { cols, .. }
            | Self::GgmlRaw { cols, .. } => *cols,
            Self::HostSpilled(h) => h.cols,
        }
    }

    /// Bytes resident on GPU (0 for [`Self::HostSpilled`]).
    pub fn byte_size(&self) -> u64 {
        match self {
            Self::Q8_0SoA { qs, scales, .. }
            | Self::U2I8 {
                plane_b2: qs,
                scales,
                ..
            } => (qs.byte_len() + scales.byte_len()) as u64,
            Self::UProg24 {
                plane_hi,
                plane_lo,
                scales,
                ..
            } => (plane_hi.byte_len() + plane_lo.byte_len() + scales.byte_len()) as u64,
            Self::U3Sliced {
                plane_b2,
                plane_b1,
                scales,
                ..
            } => (plane_b2.byte_len() + plane_b1.byte_len() + scales.byte_len()) as u64,
            Self::F32 { buf, .. } | Self::GgmlRaw { raw_u32: buf, .. } => buf.byte_len() as u64,
            Self::HostSpilled(_) => 0,
        }
    }

    /// Bytes held in Host RAM outside WDDM's GPU memory heap.
    pub fn host_bytes(&self) -> u64 {
        match self {
            Self::HostSpilled(h) => h.host_bytes(),
            _ => 0,
        }
    }

    /// Total logical tensor bytes (GPU or Host RAM).
    pub fn logical_bytes(&self) -> u64 {
        match self {
            Self::HostSpilled(h) => h.host_bytes(),
            _ => self.byte_size(),
        }
    }

    pub fn active_gpu_bytes(&self, k_used: usize) -> u64 {
        let ne = self.n_experts().max(1) as u64;
        (self.logical_bytes() / ne) * (k_used as u64)
    }
}

pub(crate) fn make_moe_proj_budgeted<'a>(
    dev: &UmaDevice,
    layout: HostMoeLayout,
    n_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    padded_rows: usize,
    planes: Vec<std::borrow::Cow<'a, [u8]>>,
    bytes_out: &mut u64,
) -> PackedMoeProj {
    let est_bytes: u64 = planes.iter().map(|p| p.len() as u64).sum();
    if !dev.try_reserve_gpu_weight_bytes(est_bytes) {
        dev.record_host_spilled_bytes(est_bytes);
        return PackedMoeProj::HostSpilled(Box::new(HostSpilledMoeProj {
            layout,
            n_experts,
            rows_per_expert,
            cols,
            padded_rows,
            planes: planes
                .into_iter()
                .map(std::borrow::Cow::into_owned)
                .collect(),
        }));
    }
    let mut bufs: Vec<GpuBuffer> = planes
        .into_iter()
        .map(|p| match p {
            std::borrow::Cow::Owned(v) => dev.create_u32_from_vec_u8(v),
            std::borrow::Cow::Borrowed(s) => dev.create_u32_from_bytes(s),
        })
        .collect();
    let mut next = || bufs.remove(0);
    let proj = match layout {
        HostMoeLayout::Q8_0SoA {
            qs_row_stride_u32,
            scales_per_row_u32,
        } => PackedMoeProj::Q8_0SoA {
            qs: next(),
            scales: next(),
            n_experts,
            rows_per_expert,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        },
        HostMoeLayout::F32 => PackedMoeProj::F32 {
            buf: next(),
            n_experts,
            rows_per_expert,
            cols,
        },
        HostMoeLayout::UProg24 => PackedMoeProj::UProg24 {
            plane_hi: next(),
            plane_lo: next(),
            scales: next(),
            n_experts,
            rows_per_expert,
            cols,
            padded_rows,
        },
        HostMoeLayout::U3Sliced => PackedMoeProj::U3Sliced {
            plane_b2: next(),
            plane_b1: next(),
            scales: next(),
            n_experts,
            rows_per_expert,
            cols,
            padded_rows,
        },
        HostMoeLayout::U2I8 => PackedMoeProj::U2I8 {
            plane_b2: next(),
            scales: next(),
            n_experts,
            rows_per_expert,
            cols,
            padded_rows,
        },
        HostMoeLayout::GgmlRaw { dtype } => PackedMoeProj::GgmlRaw {
            raw_u32: next(),
            dtype,
            n_experts,
            rows_per_expert,
            cols,
        },
    };
    *bytes_out += proj.byte_size();
    proj
}

pub(super) fn upload_q8_0_soa_moe(
    dev: &UmaDevice,
    parts: &[(&[u8], usize)],
    n_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    bytes_out: &mut u64,
) -> Result<PackedMoeProj> {
    let rep =
        dubu_core::repack::repack_q8_0_multi_into(parts, cols, false, Vec::new(), Vec::new())?;
    Ok(make_moe_proj_budgeted(
        dev,
        HostMoeLayout::Q8_0SoA {
            qs_row_stride_u32: rep.qs_row_stride_u32,
            scales_per_row_u32: rep.scales_per_row_u32,
        },
        n_experts,
        rows_per_expert,
        cols,
        rows_per_expert,
        vec![
            std::borrow::Cow::Owned(rep.qs),
            std::borrow::Cow::Owned(rep.scales),
        ],
        bytes_out,
    ))
}

fn requant_views_to_q8_0_soa_moe(
    dev: &UmaDevice,
    views: &[(&[u8], DType)],
    n_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    bytes_out: &mut u64,
) -> Result<PackedMoeProj> {
    let q8_rb = DType::Q8_0.row_bytes(cols)?;
    let total_rows = n_experts * rows_per_expert;
    let mut q8_all = vec![0u8; total_rows * q8_rb];
    let chunk_rows = 256usize;
    for (view_idx, &(raw, dt)) in views.iter().enumerate() {
        let src_rb = dt.row_bytes(cols)?;
        let expected_src = rows_per_expert * src_rb;
        if raw.len() < expected_src {
            return Err(crate::config::ModelError::Unsupported(format!(
                "moe tensor view {view_idx} too short: {} < {expected_src} ({dt:?}, cols={cols})",
                raw.len()
            )));
        }
        let view_dst = &mut q8_all
            [view_idx * rows_per_expert * q8_rb..(view_idx + 1) * rows_per_expert * q8_rb];
        view_dst
            .par_chunks_mut(chunk_rows * q8_rb)
            .enumerate()
            .try_for_each(|(chunk_idx, dst_chunk)| -> Result<()> {
                let row_start = chunk_idx * chunk_rows;
                let n_chunk = dst_chunk.len() / q8_rb;
                let mut f32_row = vec![0.0f32; cols];
                for i in 0..n_chunk {
                    let r = row_start + i;
                    dubu_core::dequantize_row(
                        dt,
                        &raw[r * src_rb..(r + 1) * src_rb],
                        &mut f32_row,
                    )?;
                    let q8_row = dubu_core::quantize_q8_0_row(&f32_row)?;
                    dst_chunk[i * q8_rb..(i + 1) * q8_rb].copy_from_slice(&q8_row);
                }
                Ok(())
            })?;
    }
    upload_q8_0_soa_moe(
        dev,
        &[(&q8_all, total_rows)],
        n_experts,
        rows_per_expert,
        cols,
        bytes_out,
    )
}

pub fn load_packed_moe_proj(
    dev: &UmaDevice,
    gguf: &GgufFile,
    packed_name: &str,
    per_exp_prefix: &str,
    n_experts: usize,
    bytes_out: &mut u64,
) -> Result<PackedMoeProj> {
    if gguf.tensors.contains_key(packed_name) {
        let info = gguf.tensor_info(packed_name)?;
        let raw = gguf.tensor_bytes(packed_name)?;
        let dims = &info.dims;
        let (cols, rows_per_expert, actual_exp) = match dims.len() {
            3 => (dims[0] as usize, dims[1] as usize, dims[2] as usize),
            2 => (dims[0] as usize, dims[1] as usize, 1usize),
            _ => {
                return Err(crate::config::ModelError::Unsupported(format!(
                    "expected 2D or 3D expert tensor {packed_name}, got {}D",
                    dims.len()
                )));
            }
        };
        let dtype = info.ggml_type.to_dtype()?;
        if dtype == DType::Q8_0 && cols.is_multiple_of(32) {
            return upload_q8_0_soa_moe(
                dev,
                &[(raw, actual_exp * rows_per_expert)],
                actual_exp,
                rows_per_expert,
                cols,
                bytes_out,
            );
        }
        if matches!(
            dtype,
            DType::Q4_K
                | DType::Q5_K
                | DType::Q6_K
                | DType::Q5_0
                | DType::IQ3_XXS
                | DType::IQ4_NL
                | DType::MXFP4
        ) && cols.is_multiple_of(dtype.block_size())
        {
            return Ok(make_moe_proj_budgeted(
                dev,
                HostMoeLayout::GgmlRaw { dtype },
                actual_exp,
                rows_per_expert,
                cols,
                rows_per_expert,
                vec![std::borrow::Cow::Borrowed(raw)],
                bytes_out,
            ));
        }
        if matches!(dtype, DType::Q4_0 | DType::Q5_1 | DType::Q3_K) && cols.is_multiple_of(32) {
            return requant_views_to_q8_0_soa_moe(
                dev,
                &[(raw, dtype)],
                1,
                actual_exp * rows_per_expert,
                cols,
                bytes_out,
            )
            .map(|p| match p {
                PackedMoeProj::Q8_0SoA {
                    qs,
                    scales,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                    ..
                } => PackedMoeProj::Q8_0SoA {
                    qs,
                    scales,
                    n_experts: actual_exp,
                    rows_per_expert,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                },
                PackedMoeProj::HostSpilled(mut h) => {
                    h.n_experts = actual_exp;
                    h.rows_per_expert = rows_per_expert;
                    h.padded_rows = rows_per_expert;
                    PackedMoeProj::HostSpilled(h)
                }
                other => other,
            });
        }
        let data = cpu_dequant_slice(dtype, raw, actual_exp * rows_per_expert, cols)?;
        return Ok(make_moe_proj_budgeted(
            dev,
            HostMoeLayout::F32,
            actual_exp,
            rows_per_expert,
            cols,
            rows_per_expert,
            vec![std::borrow::Cow::Owned(
                bytemuck::cast_slice(&data).to_vec(),
            )],
            bytes_out,
        ));
    }

    // Per-expert fallback (`blk.{l}.ffn_{gate,up,down}.{e}.weight`).
    let mut views = Vec::with_capacity(n_experts);
    let mut cols = 0usize;
    let mut rows_per_expert = 0usize;
    let mut first_dtype = None;
    for e in 0..n_experts {
        let name = format!("{per_exp_prefix}.{e}.weight");
        let info = gguf.tensor_info(&name)?;
        let raw = gguf.tensor_bytes(&name)?;
        let (r, c) = info.matrix_shape()?;
        let dt = info.ggml_type.to_dtype()?;
        if e == 0 {
            cols = c;
            rows_per_expert = r;
            first_dtype = Some(dt);
        }
        views.push((raw, dt));
    }
    if first_dtype == Some(DType::Q8_0)
        && cols.is_multiple_of(32)
        && views.iter().all(|(_, dt)| *dt == DType::Q8_0)
    {
        let parts: Vec<(&[u8], usize)> = views
            .iter()
            .map(|&(raw, _)| (raw, rows_per_expert))
            .collect();
        return upload_q8_0_soa_moe(dev, &parts, n_experts, rows_per_expert, cols, bytes_out);
    }
    if let Some(dt) = first_dtype
        && matches!(
            dt,
            DType::Q4_K
                | DType::Q5_K
                | DType::Q6_K
                | DType::Q5_0
                | DType::IQ3_XXS
                | DType::IQ4_NL
                | DType::MXFP4
        )
        && cols.is_multiple_of(dt.block_size())
        && views.iter().all(|(_, d)| *d == dt)
    {
        let total_b: usize = views.iter().map(|(raw, _)| raw.len()).sum();
        let mut cat = Vec::with_capacity(total_b);
        for &(raw, _) in &views {
            cat.extend_from_slice(raw);
        }
        return Ok(make_moe_proj_budgeted(
            dev,
            HostMoeLayout::GgmlRaw { dtype: dt },
            n_experts,
            rows_per_expert,
            cols,
            rows_per_expert,
            vec![std::borrow::Cow::Owned(cat)],
            bytes_out,
        ));
    }
    if let Some(dt) = first_dtype
        && matches!(dt, DType::Q4_0 | DType::Q5_1 | DType::Q3_K)
        && cols.is_multiple_of(32)
        && views.iter().all(|(_, d)| *d == dt)
    {
        return requant_views_to_q8_0_soa_moe(
            dev,
            &views,
            n_experts,
            rows_per_expert,
            cols,
            bytes_out,
        );
    }

    let mut f32_all = Vec::with_capacity(n_experts * rows_per_expert * cols);
    for &(raw, dt) in &views {
        f32_all.extend_from_slice(&cpu_dequant_slice(dt, raw, rows_per_expert, cols)?);
    }
    Ok(make_moe_proj_budgeted(
        dev,
        HostMoeLayout::F32,
        n_experts,
        rows_per_expert,
        cols,
        rows_per_expert,
        vec![std::borrow::Cow::Owned(
            bytemuck::cast_slice(&f32_all).to_vec(),
        )],
        bytes_out,
    ))
}

/// CPU reference LayerNorm over `[batch, w.len()]` flattened input with bias.
pub(super) fn cpu_layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = w.len();
    let batch = x.len() / n;
    let mut out = vec![0.0f32; x.len()];
    for t in 0..batch {
        let row = &x[t * n..(t + 1) * n];
        let mean: f32 = row.iter().sum::<f32>() / (n as f32);
        let var: f32 = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (n as f32);
        let inv = 1.0 / (var + eps).sqrt();
        for d in 0..n {
            out[t * n + d] = (row[d] - mean) * inv * w[d] + b[d];
        }
    }
    out
}
