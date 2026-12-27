use crate::kernels::backend::{Device, GpuBuffer};

use super::*;

#[cube(launch_unchecked)]
pub(super) fn wide_res_read_kernel(
    streams: &[f32],
    weights: &[f32],
    out: &mut [f32],
    batch: u32,
    h: u32,
    n_stream: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let h_u = h as usize;
    let ns = n_stream as usize;
    let total = (batch as usize) * h_u;
    if idx < total {
        let t = idx / h_u;
        let i = idx % h_u;
        let base = t * ns * h_u + i;
        let mut acc = 0.0f32;
        for s in 0..ns {
            acc = fma(weights[s], streams[base + s * h_u], acc);
        }
        out[idx] = acc;
    }
}

#[cube(launch_unchecked)]
pub(super) fn wide_res_write_inplace_kernel(
    streams: &mut [f32],
    mix: &[f32],
    write_w: &[f32],
    update: &[f32],
    batch: u32,
    h: u32,
    n_stream: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let h_u = h as usize;
    let ns = n_stream as usize;
    let total = (batch as usize) * h_u;
    if idx < total {
        let t = idx / h_u;
        let i = idx % h_u;
        let base = t * ns * h_u + i;
        let u = update[idx];
        let mut cur = Array::<f32>::new(4usize);
        for s in 0..ns {
            cur[s] = streams[base + s * h_u];
        }
        for s in 0..ns {
            let mut acc = write_w[s] * u;
            let m_row = s * ns;
            for k in 0..ns {
                acc = fma(mix[m_row + k], cur[k], acc);
            }
            streams[base + s * h_u] = acc;
        }
    }
}

/// Wide-residual stream read: `out[t, i] = sum_s weights[s] * streams[t, s, i]`.
pub fn wide_res_read(
    dev: &Device,
    streams: &GpuBuffer,
    weights: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    n_stream: usize,
) {
    if batch == 0 || h == 0 {
        return;
    }
    assert!(
        n_stream <= 4
            && streams.len >= batch * n_stream * h
            && weights.len >= n_stream
            && out.len >= batch * h,
        "wide_res_read buffer/stream mismatch"
    );
    let total = batch * h;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        wide_res_read_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            streams.as_arg(),
            weights.as_arg(),
            out.as_arg(),
            batch as u32,
            h as u32,
            n_stream as u32,
        );
    }
    dev.record_launch();
}

/// Fused wide-residual stream read + RMSNorm + optional block-32 FWHT + `Q8_1_BlockSum`
/// (`batch == 1` Wave32). Eliminates separate `wide_res_read` -> `rms_norm` -> `fwht_q8_1`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn wide_res_read_rms_norm_fwht_q8_1_blocksum_kernel(
    streams: &[f32],
    read_w: &[f32],
    norm_w: &[f32],
    out_normed: &mut [f32],
    q8_qs: &mut [u32],
    q8_scales: &mut [f32],
    q8_sums: &mut [u32],
    h: u32,
    n_stream: u32,
    eps: f32,
    #[comptime] emit_q8_1: bool,
    #[comptime] sh_cap: usize,
) {
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let h_u = h as usize;
    let ns = n_stream as usize;
    let lane = UNIT_POS_PLANE as usize;
    let p_id = PLANE_POS as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let bpr = h_u / 32usize;

    let mut sh_x = Shared::<[f32]>::new_slice(sh_cap);
    let mut sh_sum = Shared::<[f32]>::new_slice(32usize);

    let mut local_sq = 0.0f32;
    let mut i = tid;
    while i < h_u {
        let mut acc = 0.0f32;
        for s in 0..ns {
            acc = fma(read_w[s], streams[s * h_u + i], acc);
        }
        sh_x[i] = acc;
        local_sq = fma(acc, acc, local_sq);
        i += cdim;
    }
    let p_sq = plane_sum(local_sq);
    if lane == 0usize {
        sh_sum[p_id] = p_sq;
    }
    sync_cube();
    let mut tot_sq = 0.0f32;
    for k in 0..n_planes {
        tot_sq += sh_sum[k];
    }
    let inv_rms = 1.0f32 / f32::sqrt(tot_sq / f32::cast_from(h) + eps);

    if comptime!(emit_q8_1) {
        let mut blk = p_id;
        while blk < bpr {
            let d = blk * 32usize + lane;
            let normed = sh_x[d] * inv_rms * norm_w[d];
            out_normed[d] = normed;
            let rot = crate::kernels::norm::shuffle_fwht32_lane(normed, lane as u32);
            quantize_subblock32_q8_1_inner(
                rot, true, lane, blk, 0usize, bpr, q8_qs, q8_scales, q8_sums, true,
            );
            blk += n_planes;
        }
    } else {
        let mut j = tid;
        while j < h_u {
            out_normed[j] = sh_x[j] * inv_rms * norm_w[j];
            j += cdim;
        }
    }
}

/// Fused wide-residual stream read + RMSNorm (+ optional block-32 FWHT + `Q8_1_BlockSum` for `batch == 1`).
#[allow(clippy::too_many_arguments)]
pub fn wide_res_read_rms_norm_fwht_q8_1_blocksum(
    dev: &Device,
    streams: &GpuBuffer,
    read_w: &GpuBuffer,
    norm_w: &GpuBuffer,
    out_normed: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    q8_sums: &GpuBuffer,
    h: usize,
    n_stream: usize,
    eps: f32,
    emit_q8_1: bool,
) {
    let sh_cap = if h <= 4096 { 4096usize } else { 8192usize };
    assert!(
        n_stream <= 4
            && h <= 8192
            && sh_cap * 4 + 128 <= dev.profile.max_shared_mem_bytes
            && (!emit_q8_1 || (h.is_multiple_of(32) && dev.has_fixed_plane_dim(32))),
        "wide_res_read_rms_norm_fwht_q8_1_blocksum requirements not met"
    );
    let cube_dim =
        if dev.profile.backend_name == "rocm-hip" && h >= 2048 && dev.cube_dim_1d(1024) >= 1024 {
            1024u32
        } else {
            256u32
        };
    unsafe {
        wide_res_read_rms_norm_fwht_q8_1_blocksum_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(cube_dim),
            streams.as_arg(),
            read_w.as_arg(),
            norm_w.as_arg(),
            out_normed.as_arg(),
            q8_qs.as_arg(),
            q8_scales.as_arg(),
            q8_sums.as_arg(),
            h as u32,
            n_stream as u32,
            eps,
            emit_q8_1,
            sh_cap,
        );
    }
    dev.record_launch();
}

/// Wide-residual stream write: `streams[t, s, i] = sum_k mix[s, k] * streams[t, k, i] + write_w[s] * update[t, i]`.
#[allow(clippy::too_many_arguments)]
pub fn wide_res_write_inplace(
    dev: &Device,
    streams: &GpuBuffer,
    mix: &GpuBuffer,
    write_w: &GpuBuffer,
    update: &GpuBuffer,
    batch: usize,
    h: usize,
    n_stream: usize,
) {
    if batch == 0 || h == 0 {
        return;
    }
    assert!(
        n_stream <= 4
            && streams.len >= batch * n_stream * h
            && mix.len >= n_stream * n_stream
            && write_w.len >= n_stream
            && update.len >= batch * h,
        "wide_res_write_inplace buffer/stream mismatch"
    );
    let total = batch * h;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        wide_res_write_inplace_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            streams.as_arg(),
            mix.as_arg(),
            write_w.as_arg(),
            update.as_arg(),
            batch as u32,
            h as u32,
            n_stream as u32,
        );
    }
    dev.record_launch();
}
