use super::*;

use crate::scratch::{ExecutionScratch, WeightMatrix};
use cubecl::prelude::*;
use dubu_kernels::{Device, GpuBuffer, quant};

#[cube(launch_unchecked)]
pub(super) fn add_into_kernel(a: &[f32], b: &[f32], out: &mut [f32], len: u32) {
    let i = ABSOLUTE_POS as usize;
    if i < (len as usize) {
        out[i] = a[i] + b[i];
    }
}

#[cube(launch_unchecked)]
pub(super) fn add_inplace_kernel(dst: &mut [f32], src: &[f32], len: u32) {
    let i = ABSOLUTE_POS as usize;
    if i < (len as usize) {
        dst[i] = dst[i] + src[i];
    }
}

#[cube(launch_unchecked)]
pub(super) fn copy_slice_kernel(
    src: &[f32],
    dst: &mut [f32],
    src_off: u32,
    dst_off: u32,
    len: u32,
) {
    let i = ABSOLUTE_POS as usize;
    if i < (len as usize) {
        dst[(dst_off as usize) + i] = src[(src_off as usize) + i];
    }
}

#[cube(launch_unchecked)]
pub(super) fn mul_elem_kernel(a: &[f32], b: &[f32], out: &mut [f32], len: u32) {
    let i = ABSOLUTE_POS as usize;
    if i < (len as usize) {
        out[i] = a[i] * b[i];
    }
}

#[cube(launch_unchecked)]
pub(super) fn add_bias_kernel(buf: &mut [f32], bias: &[f32], batch: u32, cols: u32) {
    let i = ABSOLUTE_POS as usize;
    let cols_u = cols as usize;
    if i < (batch as usize) * cols_u {
        buf[i] = buf[i] + bias[i % cols_u];
    }
}

pub fn add_into(dev: &Device, a: &GpuBuffer, b: &GpuBuffer, out: &GpuBuffer, len: usize) {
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

pub fn add_inplace(dev: &Device, dst: &GpuBuffer, src: &GpuBuffer, len: usize) {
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
    dev: &Device,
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

pub fn mul_elem(dev: &Device, a: &GpuBuffer, b: &GpuBuffer, out: &GpuBuffer, len: usize) {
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

pub fn add_bias(dev: &Device, buf: &GpuBuffer, bias: &GpuBuffer, batch: usize, cols: usize) {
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
    dev: &Device,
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
pub(crate) fn is_plain_q8_1_dp4a_matrix(mat: &WeightMatrix) -> bool {
    matches!(
        mat,
        WeightMatrix::Q8_0SoA { .. }
            | WeightMatrix::Q4KSoA { .. }
            | WeightMatrix::Q4KDirect { .. }
            | WeightMatrix::Q5KSoA { .. }
            | WeightMatrix::Q6KSoA { .. }
            | WeightMatrix::Q6KDirect { .. }
    )
}

#[inline]
pub(crate) fn can_reuse_x_blocksum(prev: &WeightMatrix, cur: &WeightMatrix, batch: usize) -> bool {
    prev.cols() == cur.cols()
        && !matches!(prev, WeightMatrix::RowChunked { .. })
        && !matches!(cur, WeightMatrix::RowChunked { .. })
        && prev.rows() >= 64
        && cur.rows() >= 64
        && prev.expects_fwht_input() == cur.expects_fwht_input()
        && (batch == 1 || !cur.expects_fwht_input())
        && (prev.dtype() == cur.dtype()
            || (batch == 1 && is_plain_q8_1_dp4a_matrix(prev) && is_plain_q8_1_dp4a_matrix(cur)))
}

/// Run a group of projections sharing the same input tensor, quantizing `inp` to Q8_1 (and running
/// FWHT at most once for `batch > 1`) when compatible across projections.
pub(crate) fn linear_normed_group(
    dev: &Device,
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
        quant::fwht_rows_block32(dev, inp, &scratch.mm_normed_fwht, batch * cols);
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
    dev: &Device,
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
pub(super) fn split_interleaved_q_gate_kernel(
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
pub(super) fn split_deltanet_qkv_kernel(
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
pub(super) fn signed_sqrt_dot_gate_kernel(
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
pub(super) fn engram_graft_sparse_gate_add_kernel(
    h_norm: &[f32],
    k_norm: &[f32],
    v_t: &[f32],
    valid_mask: &[f32],
    residual: &mut [f32],
    hidden: u32,
    inv_sqrt_d: f32,
    gate_bias: f32,
    tau: f32,
    alpha_gamma: f32,
) {
    let t = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let h_u = hidden as usize;
    let off = t * h_u;

    let mut local_dot = 0.0f32;
    let mut d = tid;
    while d < h_u {
        local_dot += h_norm[off + d] * k_norm[off + d];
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
    let z = dot * inv_sqrt_d + gate_bias;
    let sig = 1.0f32 / (1.0f32 + f32::exp(-z));
    let g = f32::max(sig - tau, 0.0f32) * valid_mask[t];
    let mult = alpha_gamma * g;

    if mult > 0.0f32 {
        let mut d2 = tid;
        while d2 < h_u {
            residual[off + d2] = residual[off + d2] + mult * v_t[off + d2];
            d2 += cdim;
        }
    }
}

#[cube(launch_unchecked)]
pub(super) fn mul_broadcast_row_kernel(buf: &mut [f32], vec: &[f32], batch: u32, cols: u32) {
    let idx = ABSOLUTE_POS as usize;
    let c_u = cols as usize;
    if idx < (batch as usize) * c_u {
        buf[idx] = buf[idx] * vec[idx % c_u];
    }
}

#[cube(launch_unchecked)]
pub(super) fn scale_rows_by_vec_kernel(
    buf: &mut [f32],
    scales: &[f32],
    batch: u32,
    row_elems: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let re = row_elems as usize;
    if idx < (batch as usize) * re {
        buf[idx] = buf[idx] * scales[idx / re];
    }
}

#[cube(launch_unchecked)]
pub(super) fn interleave_pair_kernel(a: &[f32], b: &[f32], dst: &mut [f32], batch: u32, cols: u32) {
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
pub(super) fn strided_cols_kernel(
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
pub(super) fn mean_cols_kernel(src: &[f32], dst: &mut [f32], batch: u32, cols: u32) {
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
    dev: &Device,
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
    dev: &Device,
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
    dev: &Device,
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

pub fn engram_graft_sparse_gate_add(
    dev: &Device,
    h_norm: &GpuBuffer,
    k_norm: &GpuBuffer,
    v_t: &GpuBuffer,
    valid_mask: &GpuBuffer,
    residual: &GpuBuffer,
    batch: usize,
    hidden: usize,
    inv_sqrt_d: f32,
    gate_bias: f32,
    tau: f32,
    alpha_gamma: f32,
) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        engram_graft_sparse_gate_add_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            h_norm.as_arg(),
            k_norm.as_arg(),
            v_t.as_arg(),
            valid_mask.as_arg(),
            residual.as_arg(),
            hidden as u32,
            inv_sqrt_d,
            gate_bias,
            tau,
            alpha_gamma,
        );
    }
    dev.record_launch();
}

pub fn mul_broadcast_row(
    dev: &Device,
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
    dev: &Device,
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
    dev: &Device,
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
    dev: &Device,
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
    dev: &Device,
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

pub fn mean_cols(dev: &Device, src: &GpuBuffer, dst: &GpuBuffer, batch: usize, cols: usize) {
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

impl core::ops::Deref for StagedMoeProj<'_> {
    type Target = PackedMoeProj;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(p) => p,
            Self::Owned(p) => p,
        }
    }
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
