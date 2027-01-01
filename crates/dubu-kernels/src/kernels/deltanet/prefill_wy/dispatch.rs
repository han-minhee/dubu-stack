use super::*;

/// Chunked WY-Transform (`C = 32`) parallel Gated DeltaNet prefill for `d_k == 128, d_v % 8 == 0`.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_prefill_chunked_wy_with_m(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta: &GpuBuffer,
    g: &GpuBuffer,
    wy_w: &GpuBuffer,
    wy_u: &GpuBuffer,
    wy_gcum: &GpuBuffer,
    wy_m: Option<&GpuBuffer>,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
) {
    assert!(
        d_k == 128
            && d_v.is_multiple_of(8)
            && dev.plane_size_min >= 16
            && q.len.is_multiple_of(4)
            && k.len.is_multiple_of(4)
            && wy_w.len.is_multiple_of(4)
            && ssm_state.len.is_multiple_of(4),
        "gated_delta_rule_prefill_chunked_wy requires dk=128, dv%8==0, plane_size_min>=16, vec4 alignment"
    );
    let _ = wy_m;
    let n_chunks = batch.div_ceil(32) as u32;
    let tiles_v = (d_v / 8) as u32;
    unsafe {
        deltanet_wy_chunk_prep_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_chunks, n_v_heads as u32, 1),
            CubeDim::new_1d(128),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            beta.as_arg(),
            g.as_arg(),
            g.as_arg(),
            wy_w.as_arg(),
            wy_u.as_arg(),
            wy_gcum.as_arg(),
            wy_u.as_arg(),
            batch as u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_v as u32,
            q_scale,
            0u32,
            (2 * n_v_heads) as u32,
            false,
            false,
        );
        if dev.has_fixed_plane_dim(32) {
            deltanet_wy_chunk_recurrence_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_v_heads as u32, tiles_v, 1),
                CubeDim::new_2d(32, 4),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                wy_w.as_vec4_arg(),
                wy_u.as_arg(),
                wy_gcum.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
            );
        } else {
            deltanet_wy_chunk_recurrence_w16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_v_heads as u32, tiles_v, 1),
                CubeDim::new_1d(64),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                wy_w.as_vec4_arg(),
                wy_u.as_arg(),
                wy_gcum.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
            );
        }
    }
    dev.record_launch();
    dev.record_launch();
}

/// Chunked WY-Transform (`C = 32`) parallel Gated DeltaNet prefill for `d_k == 128, d_v % 8 == 0`.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_prefill_chunked_wy(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta: &GpuBuffer,
    g: &GpuBuffer,
    wy_w: &GpuBuffer,
    wy_u: &GpuBuffer,
    wy_gcum: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
) {
    gated_delta_rule_prefill_chunked_wy_with_m(
        dev, q, k, v, beta, g, wy_w, wy_u, wy_gcum, None, ssm_state, out, batch, n_k_heads,
        n_v_heads, d_k, d_v, q_scale,
    );
}

/// Chunked WY-Transform (`C = 32`) parallel Gated DeltaNet prefill directly from interleaved `beta_alpha`.
/// Uses hardware WMMA (`16x16x16` `f16 -> f32`) when `supports_cmma_f16_f32 && d_v % 32 == 0`,
/// else falls back to the register-vec4 recurrence kernel.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_prefill_chunked_wy_fused_gates(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    wy_w: &GpuBuffer,
    wy_u: &GpuBuffer,
    wy_gcum: &GpuBuffer,
    wy_m: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
) {
    gated_delta_rule_prefill_chunked_wy_fused_gates_strided(
        dev,
        q,
        k,
        v,
        beta_alpha,
        dt_bias,
        ssm_a,
        wy_w,
        wy_u,
        wy_gcum,
        wy_m,
        ssm_state,
        out,
        batch,
        n_k_heads,
        n_v_heads,
        d_k,
        d_v,
        q_scale,
        0,
        2 * n_v_heads,
    );
}

/// Strided Chunked WY-Transform (`C = 32`) parallel Gated DeltaNet prefill from interleaved `beta_alpha`.
/// Uses hardware WMMA (`16x16x16` `f16 -> f32`) when `supports_cmma_f16_f32 && d_v % 32 == 0`,
/// else falls back to the register-vec4 recurrence kernel.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_prefill_chunked_wy_fused_gates_strided(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    wy_w: &GpuBuffer,
    wy_u: &GpuBuffer,
    wy_gcum: &GpuBuffer,
    wy_m: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    ba_stride: usize,
) {
    assert!(
        d_k == 128
            && d_v.is_multiple_of(8)
            && dev.plane_size_min >= 16
            && q.len.is_multiple_of(4)
            && k.len.is_multiple_of(4)
            && wy_w.len.is_multiple_of(4)
            && ssm_state.len.is_multiple_of(4),
        "gated_delta_rule_prefill_chunked_wy_fused_gates requires dk=128, dv%8==0, plane_size_min>=16, vec4 alignment"
    );
    let _ = wy_m;
    let n_chunks = batch.div_ceil(32) as u32;
    if dev.has_fixed_plane_dim(32) && dev.supports_cmma_f16_f32 && d_v.is_multiple_of(32) {
        let tiles_v = (d_v / 32) as u32;
        unsafe {
            deltanet_wy_chunk_prep_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_chunks, n_v_heads as u32, 1),
                CubeDim::new_1d(128),
                q.as_arg(),
                k.as_arg(),
                v.as_arg(),
                beta_alpha.as_arg(),
                dt_bias.as_arg(),
                ssm_a.as_arg(),
                wy_w.as_arg(),
                wy_u.as_arg(),
                wy_gcum.as_arg(),
                wy_m.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
                ba_offset as u32,
                ba_stride as u32,
                true,
                true,
            );
            deltanet_wy_chunk_recurrence_wmma_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_v_heads as u32, tiles_v, 1),
                CubeDim::new_1d(128),
                q.as_arg(),
                k.as_arg(),
                wy_w.as_arg(),
                wy_u.as_arg(),
                wy_gcum.as_arg(),
                wy_m.as_arg(),
                ssm_state.as_arg(),
                out.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
            );
        }
        dev.record_launch();
        dev.record_launch();
        return;
    }
    let tiles_v = (d_v / 8) as u32;
    unsafe {
        deltanet_wy_chunk_prep_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_chunks, n_v_heads as u32, 1),
            CubeDim::new_1d(128),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            beta_alpha.as_arg(),
            dt_bias.as_arg(),
            ssm_a.as_arg(),
            wy_w.as_arg(),
            wy_u.as_arg(),
            wy_gcum.as_arg(),
            wy_m.as_arg(),
            batch as u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_v as u32,
            q_scale,
            ba_offset as u32,
            ba_stride as u32,
            true,
            false,
        );
        if dev.has_fixed_plane_dim(32) {
            deltanet_wy_chunk_recurrence_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_v_heads as u32, tiles_v, 1),
                CubeDim::new_2d(32, 4),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                wy_w.as_vec4_arg(),
                wy_u.as_arg(),
                wy_gcum.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
            );
        } else {
            deltanet_wy_chunk_recurrence_w16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_v_heads as u32, tiles_v, 1),
                CubeDim::new_1d(64),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                wy_w.as_vec4_arg(),
                wy_u.as_arg(),
                wy_gcum.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
            );
        }
    }
    dev.record_launch();
    dev.record_launch();
}

/// Fast 4-column Wave64 prefill DeltaNet recurrence from interleaved `beta_alpha` (`batch > 1`, `d_k == 128`, `d_v % 16 == 0`).
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_prefill_4col(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    beta_tmp: &GpuBuffer,
    g_exp_tmp: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
) {
    gated_delta_rule_prefill_4col_strided(
        dev,
        q,
        k,
        v,
        beta_alpha,
        dt_bias,
        ssm_a,
        beta_tmp,
        g_exp_tmp,
        ssm_state,
        out,
        batch,
        n_k_heads,
        n_v_heads,
        d_k,
        d_v,
        q_scale,
        0,
        2 * n_v_heads,
    );
}

/// Fast 4-column Wave64 prefill DeltaNet recurrence from a strided projection buffer.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_prefill_4col_strided(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    beta_tmp: &GpuBuffer,
    g_exp_tmp: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    ba_stride: usize,
) {
    let can_sub8 = d_v.is_multiple_of(32)
        && q.len.is_multiple_of(4)
        && k.len.is_multiple_of(4)
        && ssm_state.len.is_multiple_of(4)
        && dev.profile.plane_dim >= 8;
    assert!(
        d_k == 128 && (can_sub8 || (d_v.is_multiple_of(16) && dev.profile.plane_dim == 64)),
        "gated_delta_rule_prefill_4col requires dk=128 and sub8 or plane_dim=64"
    );
    let total_gates = batch * n_v_heads;
    let gate_cubes = (total_gates as u32).div_ceil(256);
    unsafe {
        deltanet_ba_exp_gates_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(gate_cubes, 1, 1),
            CubeDim::new_1d(256),
            beta_alpha.as_arg(),
            dt_bias.as_arg(),
            ssm_a.as_arg(),
            beta_tmp.as_arg(),
            g_exp_tmp.as_arg(),
            total_gates as u32,
            n_v_heads as u32,
            ba_offset as u32,
            ba_stride as u32,
        );
    }
    dev.record_launch();

    if can_sub8 {
        let tiles_v = d_v / 32;
        let total_wgs = (n_v_heads * tiles_v) as u32;
        unsafe {
            gated_delta_rule_step_128_sub8_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_wgs, 1, 1),
                CubeDim::new_1d(256),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                v.as_arg(),
                beta_tmp.as_arg(),
                g_exp_tmp.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
            );
        }
        dev.record_launch();
        return;
    }

    let tiles_v = d_v / 16;
    let total_wgs = (n_v_heads * tiles_v) as u32;
    unsafe {
        gated_delta_rule_step_128_4col_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(total_wgs, 1, 1),
            CubeDim::new_2d(64, 4),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            beta_tmp.as_arg(),
            g_exp_tmp.as_arg(),
            ssm_state.as_arg(),
            out.as_arg(),
            batch as u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_v as u32,
            q_scale,
        );
    }
    dev.record_launch();
}
