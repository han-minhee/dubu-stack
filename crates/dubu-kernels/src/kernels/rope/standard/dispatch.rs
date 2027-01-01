use super::*;

#[allow(clippy::too_many_arguments)]
pub fn fused_qwen4_qsa_qkv_norm_rope_kv_write(
    dev: &Device,
    q_and_gate: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    q_out: &GpuBuffer,
    q_gate_out: &GpuBuffer,
    q_norm_w: Option<&GpuBuffer>,
    k_norm_w: Option<&GpuBuffer>,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rot_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    rope_theta: f32,
    rms_eps: f32,
    neox: bool,
    kv_q8: bool,
) {
    let has_q_norm = q_norm_w.is_some();
    let has_k_norm = k_norm_w.is_some();
    let qn = q_norm_w.unwrap_or(v);
    let kn = k_norm_w.unwrap_or(v);
    let max_heads = n_heads.max(n_kv_heads) as u32;
    let cube_dim = aligned_rope_cube_dim(dev, head_dim);
    unsafe {
        fused_qwen4_qsa_qkv_norm_rope_kv_write_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, max_heads, 1),
            CubeDim::new_1d(cube_dim),
            q_and_gate.as_arg(),
            k.as_arg(),
            v.as_arg(),
            q_out.as_arg(),
            q_gate_out.as_arg(),
            qn.as_arg(),
            kn.as_arg(),
            block_table.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            pos_start as u32,
            0u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            rot_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            rope_theta,
            rms_eps,
            neox,
            has_q_norm,
            has_k_norm,
            kv_q8,
            false,
        );
    }
    dev.record_launch();
}

/// Multi-slot batched version of [`fused_qwen4_qsa_qkv_norm_rope_kv_write`] using
/// per-slot `positions[b]` and 2D `block_tables[b * bt_stride + ..]`.
#[allow(clippy::too_many_arguments)]
pub fn fused_qwen4_qsa_qkv_norm_rope_kv_write_batched(
    dev: &Device,
    q_and_gate: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    q_out: &GpuBuffer,
    q_gate_out: &GpuBuffer,
    q_norm_w: Option<&GpuBuffer>,
    k_norm_w: Option<&GpuBuffer>,
    block_tables: &GpuBuffer,
    positions: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    batch: usize,
    bt_stride: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rot_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    rope_theta: f32,
    rms_eps: f32,
    neox: bool,
    kv_q8: bool,
) {
    let has_q_norm = q_norm_w.is_some();
    let has_k_norm = k_norm_w.is_some();
    let qn = q_norm_w.unwrap_or(v);
    let kn = k_norm_w.unwrap_or(v);
    let max_heads = n_heads.max(n_kv_heads) as u32;
    let cube_dim = aligned_rope_cube_dim(dev, head_dim);
    unsafe {
        fused_qwen4_qsa_qkv_norm_rope_kv_write_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, max_heads, 1),
            CubeDim::new_1d(cube_dim),
            q_and_gate.as_arg(),
            k.as_arg(),
            v.as_arg(),
            q_out.as_arg(),
            q_gate_out.as_arg(),
            qn.as_arg(),
            kn.as_arg(),
            block_tables.as_arg(),
            positions.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            0u32,
            bt_stride as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            rot_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            rope_theta,
            rms_eps,
            neox,
            has_q_norm,
            has_k_norm,
            kv_q8,
            true,
        );
    }
    dev.record_launch();
}

pub fn rope_apply_inplace(
    dev: &Device,
    buf: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    head_dim: usize,
    cfg: RopeConfig<'_>,
) {
    rope_apply_inplace_strided(dev, buf, pos_start, 1, batch, n_heads, head_dim, cfg);
}

#[allow(clippy::too_many_arguments)]
pub fn rope_apply_inplace_strided(
    dev: &Device,
    buf: &GpuBuffer,
    pos_start: usize,
    pos_stride: usize,
    batch: usize,
    n_heads: usize,
    head_dim: usize,
    cfg: RopeConfig<'_>,
) {
    let has_custom = cfg.custom_freqs.is_some();
    let freqs = cfg.custom_freqs.unwrap_or(buf);
    let cube_dim = (head_dim as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        rope_apply_inplace_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            buf.as_arg(),
            freqs.as_arg(),
            pos_start as u32,
            pos_stride as u32,
            n_heads as u32,
            head_dim as u32,
            cfg.rot_dim as u32,
            cfg.rope_offset as u32,
            cfg.theta,
            cfg.neox,
            cfg.inverse,
            has_custom,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn rms_norm_rope_inplace(
    dev: &Device,
    buf: &GpuBuffer,
    norm_w: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    head_dim: usize,
    rms_eps: f32,
    cfg: RopeConfig<'_>,
) {
    if crate::kernels::metal::metal_rms_norm_rope_inplace(
        dev, buf, norm_w, None, pos_start, batch, n_heads, head_dim, rms_eps, cfg,
    ) {
        return;
    }
    let has_custom = cfg.custom_freqs.is_some();
    // Pass norm_w (read-only) as dummy freqs so buf (&mut) is never aliased as &[f32].
    let freqs = cfg.custom_freqs.unwrap_or(norm_w);
    let cube_dim = aligned_rope_cube_dim(dev, head_dim);
    unsafe {
        rms_norm_rope_inplace_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            buf.as_arg(),
            norm_w.as_arg(),
            freqs.as_arg(),
            norm_w.as_arg(),
            pos_start as u32,
            1u32,
            n_heads as u32,
            head_dim as u32,
            cfg.rot_dim as u32,
            cfg.rope_offset as u32,
            cfg.theta,
            rms_eps,
            cfg.neox,
            cfg.inverse,
            has_custom,
            false,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn rms_norm_rope_inplace_batched(
    dev: &Device,
    buf: &GpuBuffer,
    norm_w: &GpuBuffer,
    positions: &GpuBuffer,
    batch: usize,
    n_heads: usize,
    head_dim: usize,
    rms_eps: f32,
    cfg: RopeConfig<'_>,
) {
    if crate::kernels::metal::metal_rms_norm_rope_inplace(
        dev,
        buf,
        norm_w,
        Some(positions),
        0,
        batch,
        n_heads,
        head_dim,
        rms_eps,
        cfg,
    ) {
        return;
    }
    let has_custom = cfg.custom_freqs.is_some();
    let freqs = cfg.custom_freqs.unwrap_or(norm_w);
    let cube_dim = aligned_rope_cube_dim(dev, head_dim);
    unsafe {
        rms_norm_rope_inplace_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            buf.as_arg(),
            norm_w.as_arg(),
            freqs.as_arg(),
            positions.as_arg(),
            0u32,
            1u32,
            n_heads as u32,
            head_dim as u32,
            cfg.rot_dim as u32,
            cfg.rope_offset as u32,
            cfg.theta,
            rms_eps,
            cfg.neox,
            cfg.inverse,
            has_custom,
            true,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn fused_rope_kv_write_packed_qkv(
    dev: &Device,
    qkv: &GpuBuffer,
    q_out: &GpuBuffer,
    q_norm_w: Option<&GpuBuffer>,
    k_norm_w: Option<&GpuBuffer>,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    rms_eps: f32,
    kv_q8: bool,
    cfg: RopeConfig<'_>,
) {
    let has_q_norm = q_norm_w.is_some();
    let has_k_norm = k_norm_w.is_some();
    let qn = q_norm_w.unwrap_or(qkv);
    let kn = k_norm_w.unwrap_or(qkv);
    let has_custom = cfg.custom_freqs.is_some();
    let freqs = cfg.custom_freqs.unwrap_or(qkv);
    let qkv_stride = if cfg.tie_k_v {
        (n_heads + n_kv_heads) * head_dim
    } else {
        (n_heads + 2 * n_kv_heads) * head_dim
    };
    let max_heads = n_heads.max(n_kv_heads) as u32;
    let cube_dim = aligned_rope_cube_dim(dev, head_dim);

    unsafe {
        fused_rope_kv_write_packed_qkv_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, max_heads, 1),
            CubeDim::new_1d(cube_dim),
            qkv.as_arg(),
            q_out.as_arg(),
            qn.as_arg(),
            kn.as_arg(),
            freqs.as_arg(),
            block_table.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            cfg.rot_dim as u32,
            cfg.rope_offset as u32,
            block_size as u32,
            row_stride_u32 as u32,
            qkv_stride as u32,
            0u32,
            cfg.theta,
            rms_eps,
            cfg.neox,
            cfg.inverse,
            has_custom,
            has_q_norm,
            has_k_norm,
            cfg.v_rms_norm,
            cfg.tie_k_v,
            cfg.write_kv,
            kv_q8,
            false,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn fused_rope_kv_write_packed_qkv_batched(
    dev: &Device,
    qkv: &GpuBuffer,
    q_out: &GpuBuffer,
    q_norm_w: Option<&GpuBuffer>,
    k_norm_w: Option<&GpuBuffer>,
    block_tables: &GpuBuffer,
    positions: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    batch: usize,
    max_blocks: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    rms_eps: f32,
    kv_q8: bool,
    cfg: RopeConfig<'_>,
) {
    let has_q_norm = q_norm_w.is_some();
    let has_k_norm = k_norm_w.is_some();
    let qn = q_norm_w.unwrap_or(qkv);
    let kn = k_norm_w.unwrap_or(qkv);
    let has_custom = cfg.custom_freqs.is_some();
    let freqs = cfg.custom_freqs.unwrap_or(qkv);
    let qkv_stride = if cfg.tie_k_v {
        (n_heads + n_kv_heads) * head_dim
    } else {
        (n_heads + 2 * n_kv_heads) * head_dim
    };
    let max_heads = n_heads.max(n_kv_heads) as u32;
    let cube_dim = aligned_rope_cube_dim(dev, head_dim);

    unsafe {
        fused_rope_kv_write_packed_qkv_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, max_heads, 1),
            CubeDim::new_1d(cube_dim),
            qkv.as_arg(),
            q_out.as_arg(),
            qn.as_arg(),
            kn.as_arg(),
            freqs.as_arg(),
            block_tables.as_arg(),
            positions.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            0u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            cfg.rot_dim as u32,
            cfg.rope_offset as u32,
            block_size as u32,
            row_stride_u32 as u32,
            qkv_stride as u32,
            max_blocks as u32,
            cfg.theta,
            rms_eps,
            cfg.neox,
            cfg.inverse,
            has_custom,
            has_q_norm,
            has_k_norm,
            cfg.v_rms_norm,
            cfg.tie_k_v,
            cfg.write_kv,
            kv_q8,
            true,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn fused_rope_kv_write_ex(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    q_norm_w: Option<&GpuBuffer>,
    k_norm_w: Option<&GpuBuffer>,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    rms_eps: f32,
    kv_q8: bool,
    cfg: RopeConfig<'_>,
) {
    let has_q_norm = q_norm_w.is_some();
    let has_k_norm = k_norm_w.is_some();
    let qn = q_norm_w.unwrap_or(v);
    let kn = k_norm_w.unwrap_or(v);
    let has_custom = cfg.custom_freqs.is_some();
    let freqs = cfg.custom_freqs.unwrap_or(v);
    let max_heads = n_heads.max(n_kv_heads) as u32;
    let cpu = dev.profile.backend_name == "cpu";
    let cube_dim = if cpu {
        1
    } else {
        aligned_rope_cube_dim(dev, head_dim)
    };

    unsafe {
        fused_rope_kv_write_ex_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, max_heads, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            qn.as_arg(),
            kn.as_arg(),
            freqs.as_arg(),
            block_table.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            cfg.rot_dim as u32,
            cfg.rope_offset as u32,
            block_size as u32,
            row_stride_u32 as u32,
            0u32,
            cfg.theta,
            rms_eps,
            cfg.neox,
            cfg.inverse,
            has_custom,
            has_q_norm,
            has_k_norm,
            cfg.v_rms_norm,
            cfg.tie_k_v,
            cfg.write_kv,
            kv_q8,
            false,
            cpu,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn fused_rope_kv_write_ex_batched(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    q_norm_w: Option<&GpuBuffer>,
    k_norm_w: Option<&GpuBuffer>,
    block_tables: &GpuBuffer,
    positions: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    batch: usize,
    max_blocks: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    rms_eps: f32,
    kv_q8: bool,
    cfg: RopeConfig<'_>,
) {
    let has_q_norm = q_norm_w.is_some();
    let has_k_norm = k_norm_w.is_some();
    let qn = q_norm_w.unwrap_or(v);
    let kn = k_norm_w.unwrap_or(v);
    let has_custom = cfg.custom_freqs.is_some();
    let freqs = cfg.custom_freqs.unwrap_or(v);
    let max_heads = n_heads.max(n_kv_heads) as u32;
    let cpu = dev.profile.backend_name == "cpu";
    let cube_dim = if cpu {
        1
    } else {
        aligned_rope_cube_dim(dev, head_dim)
    };

    unsafe {
        fused_rope_kv_write_ex_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, max_heads, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            qn.as_arg(),
            kn.as_arg(),
            freqs.as_arg(),
            block_tables.as_arg(),
            positions.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            0u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            cfg.rot_dim as u32,
            cfg.rope_offset as u32,
            block_size as u32,
            row_stride_u32 as u32,
            max_blocks as u32,
            cfg.theta,
            rms_eps,
            cfg.neox,
            cfg.inverse,
            has_custom,
            has_q_norm,
            has_k_norm,
            cfg.v_rms_norm,
            cfg.tie_k_v,
            cfg.write_kv,
            kv_q8,
            true,
            cpu,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn fused_rope_kv_write_indirect(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    q_norm_w: Option<&GpuBuffer>,
    k_norm_w: Option<&GpuBuffer>,
    block_table: &GpuBuffer,
    pos_buf: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    rope_theta: f32,
    rms_eps: f32,
    neox: bool,
    kv_q8: bool,
) {
    let cfg = RopeConfig::standard(head_dim, rope_theta, neox);
    fused_rope_kv_write_ex_batched(
        dev,
        q,
        k,
        v,
        q_norm_w,
        k_norm_w,
        block_table,
        pos_buf,
        k_cache,
        v_cache,
        1,
        0,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        row_stride_u32,
        rms_eps,
        kv_q8,
        cfg,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn fused_rope_kv_write(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    q_norm_w: Option<&GpuBuffer>,
    k_norm_w: Option<&GpuBuffer>,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    rope_theta: f32,
    rms_eps: f32,
    neox: bool,
    kv_q8: bool,
) {
    fused_rope_kv_write_ex(
        dev,
        q,
        k,
        v,
        q_norm_w,
        k_norm_w,
        block_table,
        k_cache,
        v_cache,
        pos_start,
        batch,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        row_stride_u32,
        rms_eps,
        kv_q8,
        RopeConfig::standard(head_dim, rope_theta, neox),
    );
}

/// Write `K` and `V` tensors directly into paged KV cache without applying RoPE or QK-RMSNorm
/// (used after Inkling 2 ShortConv / L2-clip / weightless V-norm).
#[allow(clippy::too_many_arguments)]
pub fn kv_write_only(
    dev: &Device,
    k: &GpuBuffer,
    v: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
) {
    // Reuse fused_rope_kv_write_ex with rot_dim=0 and n_heads=n_kv_heads so Q is untouched (rot_dim=0)
    //Wait: fused_rope_kv_write_ex writes to q if h < nh! Pass a dummy 1-head? No, pass `k` as `q`?
    // Even safer: pass `v`? No, if rot_dim=0, Q[b, h, d] writes back q_val (unchanged)! Still, avoid aliasing:
    // keep a dedicated tiny kernel or pass scratch. Let's use a dedicated kernel so k is read-only!
    let cube_dim = (head_dim as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        kv_write_only_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_kv_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            k.as_arg(),
            v.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            pos_start as u32,
            n_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            kv_q8,
        );
    }
    dev.record_launch();
}

/// Tied `K == V` KV-cache write without aliasing two mutable buffers (used by MLA/HY4).
#[allow(clippy::too_many_arguments)]
pub fn kv_write_tied_only(
    dev: &Device,
    k: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
) {
    let cube_dim = (head_dim as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        kv_write_tied_only_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_kv_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            k.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            pos_start as u32,
            n_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            kv_q8,
        );
    }
    dev.record_launch();
}
