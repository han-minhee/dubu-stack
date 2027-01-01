use super::*;

/// Zero-LDS single-pass `(optional residual += delta + optional peer_bf16) -> RMSNorm -> FWHT_32 -> Q8_1`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn fused_add_comm_bf16_rms_norm_fwht_q8_1_shuffle_kernel(
    residual: &mut [f32],
    delta_local: &[f32],
    peer_bf16: &[u32],
    weight: &[f32],
    normed: &mut [f32],
    normed_fwht: &mut [f32],
    q8_qs: &mut [u32],
    q8_scales: &mut [f32],
    cols: u32,
    eps: f32,
    #[comptime] do_add: bool,
    #[comptime] has_peer_bf16: bool,
    #[comptime] write_fwht: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;
    let blks_per_row = cols_usize / 32usize;

    let mut local_ss = 0.0f32;
    let mut c = tid;
    while c < cols_usize {
        let elem_idx = row_off + c;
        let base_v = residual[elem_idx];
        let u = if comptime!(do_add && has_peer_bf16) {
            let p_word = peer_bf16[elem_idx / 2usize];
            let pv = if (c & 1usize) == 0usize {
                f32::reinterpret((p_word & 0xFFFFu32) << 16u32)
            } else {
                f32::reinterpret(p_word & 0xFFFF_0000u32)
            };
            let v = base_v + delta_local[elem_idx] + pv;
            residual[elem_idx] = v;
            v
        } else if comptime!(do_add) {
            let v = base_v + delta_local[elem_idx];
            residual[elem_idx] = v;
            v
        } else {
            base_v
        };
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
        let rot = if comptime!(write_fwht) {
            let r = shuffle_fwht32_lane(nv, lane32);
            normed_fwht[row_off + c2] = r;
            r
        } else {
            nv
        };

        let abs_r = f32::abs(rot);
        let mut amax = f32::max(abs_r, plane_shuffle_xor(abs_r, 1u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 16u32));

        let d = amax / 127.0f32;
        let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
        let q = i32::cast_from(f32::clamp(f32::round(rot * inv_d), -127.0f32, 127.0f32));
        let q0 = u32::reinterpret(q) & 0xFFu32;
        let q1 = plane_shuffle_xor(q0, 1u32);
        let q2 = plane_shuffle_xor(q0, 2u32);
        let q3 = plane_shuffle_xor(q0, 3u32);

        let blk = row * blks_per_row + (c2 / 32usize);
        if lane32 == 0u32 {
            q8_scales[blk] = d;
        }
        if (lane32 & 3u32) == 0u32 {
            q8_qs[blk * 8usize + ((lane32 >> 2u32) as usize)] =
                q0 | (q1 << 8u32) | (q2 << 16u32) | (q3 << 24u32);
        }
        c2 += cube_dim;
    }
}

/// Fused Residual Add + RMSNorm + block-32 FWHT + Q8_1 quantization in one kernel pass.
#[allow(clippy::too_many_arguments)]
pub fn fused_add_rms_norm_fwht_q8_1(
    dev: &Device,
    residual: &GpuBuffer,
    delta: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    normed_fwht: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    if dev.profile.plane_dim >= 32 && cols.is_multiple_of(32) {
        let cube_dim = dev.cube_dim_1d(256);
        unsafe {
            fused_add_comm_bf16_rms_norm_fwht_q8_1_shuffle_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(cube_dim),
                residual.as_arg(),
                delta.as_arg(),
                delta.as_arg(),
                weight.as_arg(),
                normed.as_arg(),
                normed_fwht.as_arg(),
                q8_qs.as_arg(),
                q8_scales.as_arg(),
                cols as u32,
                eps,
                true,
                false,
                true,
            );
        }
        dev.record_launch();
    } else {
        fused_add_rms_norm_fwht(
            dev,
            residual,
            delta,
            weight,
            normed,
            normed_fwht,
            rows,
            cols,
            eps,
        );
        crate::kernels::gemv::quantize_f32_to_q8_1(dev, normed_fwht, q8_qs, q8_scales, rows, cols);
    }
}

/// Fused `residual += delta_local + peer_bf16` + RMSNorm + block-32 FWHT + Q8_1 quantization in one pass.
#[allow(clippy::too_many_arguments)]
pub fn fused_add_comm_bf16_rms_norm_fwht_q8_1(
    dev: &Device,
    residual: &GpuBuffer,
    delta_local: &GpuBuffer,
    peer_bf16_u32: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    normed_fwht: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    if dev.profile.plane_dim >= 32 && cols.is_multiple_of(32) {
        let cube_dim = dev.cube_dim_1d(256);
        unsafe {
            fused_add_comm_bf16_rms_norm_fwht_q8_1_shuffle_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(cube_dim),
                residual.as_arg(),
                delta_local.as_arg(),
                peer_bf16_u32.as_arg(),
                weight.as_arg(),
                normed.as_arg(),
                normed_fwht.as_arg(),
                q8_qs.as_arg(),
                q8_scales.as_arg(),
                cols as u32,
                eps,
                true,
                true,
                true,
            );
        }
        dev.record_launch();
    } else {
        fused_add_comm_bf16_rms_norm_fwht(
            dev,
            residual,
            delta_local,
            peer_bf16_u32,
            weight,
            normed,
            normed_fwht,
            rows,
            cols,
            eps,
        );
        crate::kernels::gemv::quantize_f32_to_q8_1(dev, normed_fwht, q8_qs, q8_scales, rows, cols);
    }
}

/// Fused RMSNorm + block-32 FWHT + Q8_1 quantization in one pass.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_fwht_q8_1(
    dev: &Device,
    x: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    normed_fwht: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    if dev.profile.plane_dim >= 32 && cols.is_multiple_of(32) {
        let cube_dim = dev.cube_dim_1d(256);
        unsafe {
            fused_add_comm_bf16_rms_norm_fwht_q8_1_shuffle_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(cube_dim),
                x.as_arg(),
                x.as_arg(),
                x.as_arg(),
                weight.as_arg(),
                normed.as_arg(),
                normed_fwht.as_arg(),
                q8_qs.as_arg(),
                q8_scales.as_arg(),
                cols as u32,
                eps,
                false,
                false,
                true,
            );
        }
        dev.record_launch();
    } else {
        rms_norm_fwht(dev, x, weight, normed, normed_fwht, rows, cols, eps);
        crate::kernels::gemv::quantize_f32_to_q8_1(dev, normed_fwht, q8_qs, q8_scales, rows, cols);
    }
}
