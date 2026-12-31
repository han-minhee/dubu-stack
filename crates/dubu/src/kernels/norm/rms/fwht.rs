use super::*;

/// Fused Residual Add + RMSNorm + block-32 FWHT in one kernel pass (`plane_dim >= 32`, `cols % 32 == 0`).
#[cube(launch_unchecked)]
pub(in super::super) fn fused_add_rms_norm_fwht_shuffle_kernel(
    residual: &mut [f32],
    delta: &[f32],
    weight: &[f32],
    normed: &mut [f32],
    normed_fwht: &mut [f32],
    cols: u32,
    eps: f32,
    #[comptime] do_add: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;

    let mut local_ss = 0.0f32;
    let mut c = tid;
    while c < cols_usize {
        let base_v = residual[row_off + c];
        let updated = if do_add {
            let u = base_v + delta[row_off + c];
            residual[row_off + c] = u;
            u
        } else {
            base_v
        };
        local_ss += updated * updated;
        c += cube_dim;
    }

    let plane_ss = plane_sum(local_ss);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_ss;
    }
    sync_cube();

    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_ss = 0.0f32;
    for p in 0..n_planes {
        total_ss += shared[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_ss / f32::cast_from(cols) + eps);
    let lane32 = (tid % 32usize) as u32;

    let mut c2 = tid;
    while c2 < cols_usize {
        let nv = residual[row_off + c2] * inv_rms * weight[c2];
        normed[row_off + c2] = nv;
        normed_fwht[row_off + c2] = shuffle_fwht32_lane(nv, lane32);
        c2 += cube_dim;
    }
}

/// Fused Residual Add + RMSNorm + block-32 FWHT (`normed` and `normed_fwht` written together).
#[allow(clippy::too_many_arguments)]
pub fn fused_add_rms_norm_fwht(
    dev: &Device,
    residual: &GpuBuffer,
    delta: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    normed_fwht: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    if crate::kernels::metal::metal_fused_add_rms_norm_fwht_vec4(
        dev,
        residual,
        delta,
        weight,
        normed,
        normed_fwht,
        rows,
        cols,
        eps,
        true,
    ) {
        return;
    }
    if dev.profile.plane_dim >= 32 && cols.is_multiple_of(32) {
        let cube_dim = dev.cube_dim_1d(256);
        unsafe {
            fused_add_rms_norm_fwht_shuffle_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(cube_dim),
                residual.as_arg(),
                delta.as_arg(),
                weight.as_arg(),
                normed.as_arg(),
                normed_fwht.as_arg(),
                cols as u32,
                eps,
                true,
            );
        }
        dev.record_launch();
    } else {
        fused_add_rms_norm(dev, residual, delta, weight, normed, rows, cols, eps);
        crate::kernels::quant::fwht_rows_block32(dev, normed, normed_fwht, rows * cols);
    }
}

/// Fused `residual += delta_local + unpack_bf16(peer_bf16)`, RMSNorm, and optional block-32 FWHT in one pass.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn fused_add_comm_bf16_rms_norm_fwht_shuffle_kernel(
    residual: &mut [f32],
    delta_local: &[f32],
    peer_bf16: &[u32],
    weight: &[f32],
    normed: &mut [f32],
    normed_fwht: &mut [f32],
    cols: u32,
    eps: f32,
    #[comptime] write_fwht: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;

    let mut local_ss = 0.0f32;
    let mut c = tid;
    while c < cols_usize {
        let base_v = residual[row_off + c];
        let elem_idx = row_off + c;
        let p_word = peer_bf16[elem_idx / 2usize];
        let pv = if (c & 1usize) == 0usize {
            f32::reinterpret((p_word & 0xFFFFu32) << 16u32)
        } else {
            f32::reinterpret(p_word & 0xFFFF_0000u32)
        };
        let u = base_v + delta_local[elem_idx] + pv;
        residual[elem_idx] = u;
        local_ss += u * u;
        c += cube_dim;
    }

    let plane_ss = plane_sum(local_ss);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_ss;
    }
    sync_cube();

    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_ss = 0.0f32;
    for p in 0..n_planes {
        total_ss += shared[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_ss / f32::cast_from(cols) + eps);
    let lane32 = (tid % 32usize) as u32;

    let mut c2 = tid;
    while c2 < cols_usize {
        let nv = residual[row_off + c2] * inv_rms * weight[c2];
        normed[row_off + c2] = nv;
        if comptime!(write_fwht) {
            normed_fwht[row_off + c2] = shuffle_fwht32_lane(nv, lane32);
        }
        c2 += cube_dim;
    }
}

/// Single-launch AllReduce(optional BF16 peer) + Residual Add + RMSNorm + FWHT_32 + Q8_1_BlockSum.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum_kernel(
    residual: &mut [f32],
    delta_local: &[f32],
    peer_bf16: &[u32],
    weight: &[f32],
    normed: &mut [f32],
    q8_qs: &mut [u32],
    q8_scales: &mut [f32],
    q8_sums: &mut [i32],
    cols: u32,
    eps: f32,
    #[comptime] do_add: bool,
    #[comptime] has_comm: bool,
    #[comptime] has_weight: bool,
    #[comptime] write_normed: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;
    let bpr = cols_usize / 32usize;

    let mut local_ss = 0.0f32;
    let mut c = tid;
    while c < cols_usize {
        let elem_idx = row_off + c;
        let base_v = residual[elem_idx];
        let updated = if comptime!(do_add) {
            let d = delta_local[elem_idx];
            let mut pv = 0.0f32;
            if comptime!(has_comm) {
                let p_word = peer_bf16[elem_idx / 2usize];
                if (c & 1usize) == 0usize {
                    pv = f32::reinterpret((p_word & 0xFFFFu32) << 16u32);
                } else {
                    pv = f32::reinterpret(p_word & 0xFFFF_0000u32);
                }
            }
            let u = base_v + d + pv;
            residual[elem_idx] = u;
            u
        } else {
            base_v
        };
        local_ss += updated * updated;
        c += cube_dim;
    }

    let plane_ss = plane_sum(local_ss);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_ss;
    }
    sync_cube();

    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_ss = 0.0f32;
    for p in 0..n_planes {
        total_ss += shared[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_ss / f32::cast_from(cols) + eps);
    let lane32 = (tid % 32usize) as u32;

    let mut c2 = tid;
    while c2 < cols_usize {
        let nv = if comptime!(has_weight) {
            residual[row_off + c2] * inv_rms * weight[c2]
        } else {
            residual[row_off + c2] * inv_rms
        };
        if comptime!(write_normed) {
            normed[row_off + c2] = nv;
        }
        let v_rot = shuffle_fwht32_lane(nv, lane32);

        let mut amax = f32::abs(v_rot);
        amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 16u32));

        let d = amax / 127.0f32;
        let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
        let q = i32::cast_from(f32::clamp(f32::round(v_rot * inv_d), -127.0f32, 127.0f32));

        let mut q_sum = q;
        q_sum += plane_shuffle_xor(q_sum, 1u32);
        q_sum += plane_shuffle_xor(q_sum, 2u32);
        q_sum += plane_shuffle_xor(q_sum, 4u32);
        q_sum += plane_shuffle_xor(q_sum, 8u32);
        q_sum += plane_shuffle_xor(q_sum, 16u32);

        let b0 = u32::reinterpret(q) & 0xFFu32;
        let b1 = plane_shuffle_xor(b0, 1u32);
        let pair = b0 | (b1 << 8u32);
        let pair_hi = plane_shuffle_xor(pair, 2u32);

        let blk = row * bpr + (c2 / 32usize);
        if lane32 == 0u32 {
            q8_scales[blk] = d;
            q8_sums[blk] = q_sum;
        }
        if (lane32 % 4u32) == 0u32 {
            q8_qs[blk * 8usize + (lane32 as usize) / 4usize] = pair | (pair_hi << 16u32);
        }
        c2 += cube_dim;
    }
}

/// Fused optional AllReduce(`peer_bf16`) + Residual Add(`delta_local`) + RMSNorm + FWHT_32 + `Q8_1_BlockSum`.
#[allow(clippy::too_many_arguments)]
pub fn fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum(
    dev: &Device,
    residual: &GpuBuffer,
    delta_local: Option<&GpuBuffer>,
    peer_bf16_u32: Option<&GpuBuffer>,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    q8_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    let do_add = delta_local.is_some();
    let has_comm = do_add && peer_bf16_u32.is_some();
    if dev.plane_size_min >= 32 && cols.is_multiple_of(32) {
        let cube_dim = dev.cube_dim_1d(256).max(32);
        let dl = delta_local.unwrap_or(residual);
        let pb = peer_bf16_u32.unwrap_or(residual);
        unsafe {
            fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(cube_dim),
                residual.as_arg(),
                dl.as_arg(),
                pb.as_arg(),
                weight.as_arg(),
                normed.as_arg(),
                q8_qs.as_arg(),
                q8_scales.as_arg(),
                q8_sums.as_arg(),
                cols as u32,
                eps,
                do_add,
                has_comm,
                true,
                true,
            );
        }
        dev.record_launch();
    } else {
        match (delta_local, peer_bf16_u32) {
            (Some(dl), Some(pb)) => {
                fused_add_comm_bf16_rms_norm(
                    dev, residual, dl, pb, weight, normed, rows, cols, eps,
                );
            }
            (Some(dl), None) => {
                fused_add_rms_norm(dev, residual, dl, weight, normed, rows, cols, eps);
            }
            _ => {
                rms_norm(dev, residual, weight, normed, rows, cols, eps);
            }
        }
        crate::kernels::quant::fwht_rows_block32_q8_1_blocksum(
            dev,
            normed,
            q8_qs,
            q8_scales,
            q8_sums,
            rows * cols,
        );
    }
}

/// Single-node fused RMSNorm + block-32 FWHT + `Q8_1_BlockSum` (`q8_qs`, `q8_scales`, `q8_sums`).
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_fwht_q8_1_blocksum(
    dev: &Device,
    x: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    q8_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum(
        dev, x, None, None, weight, normed, q8_qs, q8_scales, q8_sums, rows, cols, eps,
    );
}

/// Fused weightless RMSNorm + block-32 FWHT + `Q8_1_BlockSum` (`q8_qs`, `q8_scales`, `q8_sums`).
/// Eliminates the intermediate F32 normalized buffer roundtrip (e.g. DeepSeek V4.1 mHC `fn_w`).
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_no_weight_fwht_q8_1_blocksum(
    dev: &Device,
    x: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    q8_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    if dev.plane_size_min >= 32 && cols.is_multiple_of(32) {
        let cube_dim = dev.cube_dim_1d(256).max(32);
        unsafe {
            fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(cube_dim),
                x.as_arg(),
                x.as_arg(),
                x.as_arg(),
                x.as_arg(),
                x.as_arg(),
                q8_qs.as_arg(),
                q8_scales.as_arg(),
                q8_sums.as_arg(),
                cols as u32,
                eps,
                false,
                false,
                false,
                false,
            );
        }
        dev.record_launch();
    } else {
        let tmp = dev.empty_f32(rows * cols);
        rms_norm_no_weight(dev, x, &tmp, rows, cols, eps);
        crate::kernels::quant::fwht_rows_block32_q8_1_blocksum(
            dev,
            &tmp,
            q8_qs,
            q8_scales,
            q8_sums,
            rows * cols,
        );
    }
}

/// Single-node fused Residual Add (`residual += delta`) + RMSNorm + block-32 FWHT + `Q8_1_BlockSum`.
#[allow(clippy::too_many_arguments)]
pub fn fused_add_rms_norm_fwht_q8_1_blocksum(
    dev: &Device,
    residual: &GpuBuffer,
    delta: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    q8_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum(
        dev,
        residual,
        Some(delta),
        None,
        weight,
        normed,
        q8_qs,
        q8_scales,
        q8_sums,
        rows,
        cols,
        eps,
    );
}

/// Fused `residual += delta_local + peer_bf16` + RMSNorm + block-32 FWHT (`normed` & `normed_fwht`).
#[allow(clippy::too_many_arguments)]
pub fn fused_add_comm_bf16_rms_norm_fwht(
    dev: &Device,
    residual: &GpuBuffer,
    delta_local: &GpuBuffer,
    peer_bf16_u32: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    normed_fwht: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    if dev.profile.plane_dim >= 32 && cols.is_multiple_of(32) {
        let cube_dim = dev.cube_dim_1d(256);
        unsafe {
            fused_add_comm_bf16_rms_norm_fwht_shuffle_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(cube_dim),
                residual.as_arg(),
                delta_local.as_arg(),
                peer_bf16_u32.as_arg(),
                weight.as_arg(),
                normed.as_arg(),
                normed_fwht.as_arg(),
                cols as u32,
                eps,
                true,
            );
        }
        dev.record_launch();
    } else {
        crate::kernels::quant::add_f32_with_bf16_u32(
            dev,
            delta_local,
            peer_bf16_u32,
            delta_local,
            rows * cols,
        );
        fused_add_rms_norm_fwht(
            dev,
            residual,
            delta_local,
            weight,
            normed,
            normed_fwht,
            rows,
            cols,
            eps,
        );
    }
}

/// Fused `residual += delta_local + peer_bf16` + RMSNorm (no FWHT).
#[allow(clippy::too_many_arguments)]
pub fn fused_add_comm_bf16_rms_norm(
    dev: &Device,
    residual: &GpuBuffer,
    delta_local: &GpuBuffer,
    peer_bf16_u32: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    if dev.profile.plane_dim >= 32 && cols.is_multiple_of(32) {
        let cube_dim = dev.cube_dim_1d(256);
        unsafe {
            fused_add_comm_bf16_rms_norm_fwht_shuffle_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(cube_dim),
                residual.as_arg(),
                delta_local.as_arg(),
                peer_bf16_u32.as_arg(),
                weight.as_arg(),
                normed.as_arg(),
                normed.as_arg(),
                cols as u32,
                eps,
                false,
            );
        }
        dev.record_launch();
    } else {
        crate::kernels::quant::add_residual_comm_bf16_u32(
            dev,
            residual,
            delta_local,
            peer_bf16_u32,
            rows * cols,
        );
        rms_norm(dev, residual, weight, normed, rows, cols, eps);
    }
}

/// Fused RMSNorm + block-32 FWHT (`normed` and `normed_fwht` written in one pass).
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_fwht(
    dev: &Device,
    x: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    normed_fwht: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    if crate::kernels::metal::metal_fused_add_rms_norm_fwht_vec4(
        dev,
        x,
        x,
        weight,
        normed,
        normed_fwht,
        rows,
        cols,
        eps,
        false,
    ) {
        return;
    }
    if dev.profile.plane_dim >= 32 && cols.is_multiple_of(32) {
        let cube_dim = dev.cube_dim_1d(256);
        unsafe {
            fused_add_rms_norm_fwht_shuffle_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(cube_dim),
                x.as_arg(),
                x.as_arg(),
                weight.as_arg(),
                normed.as_arg(),
                normed_fwht.as_arg(),
                cols as u32,
                eps,
                false,
            );
        }
        dev.record_launch();
    } else {
        rms_norm(dev, x, weight, normed, rows, cols, eps);
        crate::kernels::quant::fwht_rows_block32(dev, normed, normed_fwht, rows * cols);
    }
}
