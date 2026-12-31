use super::super::prefill::*;
use super::super::*;
use super::{
    choose_split_kv, flash_attention_ex_kernel, flash_attention_plane_kernel,
    flash_attention_plane_narrow_kernel, flash_attention_plane_q8_1_kernel,
    flash_attention_split_kv_gqa4_w64_kernel, flash_attention_split_kv_narrow_kernel,
    flash_attention_split_reduce_exp2_kernel, flash_attention_split_reduce_narrow_exp2_kernel,
    flash_attention_split_reduce_q8_1_exp2_kernel, launch_split_kv_batched, launch_split_kv_pass1,
};
use crate::kernels::backend::{Device, GpuBuffer};

#[allow(clippy::too_many_arguments)]
pub fn flash_attention_ex(
    dev: &Device,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    flash_attention_ex_with_split(
        dev,
        q,
        block_table,
        k_cache,
        v_cache,
        out,
        None,
        pos_start,
        batch,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        row_stride_u32,
        kv_q8,
        cfg,
    );
}
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_ex_with_split(
    dev: &Device,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out: &GpuBuffer,
    split_buf: Option<&GpuBuffer>,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    let has_sinks = cfg.sinks.is_some();
    let sinks_buf = cfg.sinks.unwrap_or(q);
    let prof_plane_dim = dev.profile.plane_dim as usize;
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if prof_plane_dim == 32
        && dev.supports_cmma_f16_f32
        && batch >= 16
        && matches!(head_dim, 64 | 128 | 256 | 512)
        && n_heads > 0
        && n_kv_heads > 0
        && n_heads.is_multiple_of(n_kv_heads)
        && std::env::var_os("DUBU_DEV_NO_HIPRTC_PREFILL_ATTN").is_none()
        && crate::kernels::hiprtc::try_causal_flash_attention_prefill(
            dev,
            q,
            block_table,
            k_cache,
            v_cache,
            sinks_buf,
            out,
            pos_start,
            batch,
            n_heads,
            n_kv_heads,
            head_dim,
            block_size,
            row_stride_u32,
            cfg.window_size,
            cfg.scale,
            has_sinks,
            kv_q8,
        )
    {
        return;
    }
    if prof_plane_dim == 32
        && dev.supports_cmma_f16_f32
        && dev.profile.max_shared_mem_bytes >= wmma_flash_attn_required_lds(head_dim)
        && batch >= 16
        && (head_dim == 128 || head_dim == 256 || head_dim == 512)
        && n_heads > 0
        && n_kv_heads > 0
        && n_heads.is_multiple_of(n_kv_heads)
    {
        let x_cubes = batch.div_ceil(16) as u32;
        unsafe {
            flash_attention_prefill_wmma_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(x_cubes, n_heads as u32, 1),
                CubeDim::new_1d(128),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                pos_start as u32,
                batch as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                row_stride_u32 as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                head_dim,
                dev.wmma_f16_stride(32),
            );
        }
        dev.record_launch();
        return;
    }
    // Apple Silicon `cmma8` (`8x8x8`) prefill path (<= 32 KiB threadgroup memory).
    // Intentionally does NOT gate on `!dev.supports_cmma_f16_f32`: if a 32 KiB GPU such as
    // future Apple M5 Metal 4 exposes 16x16 cooperative tensors (`supports_cmma_f16_f32`),
    // `head_dim = 128` takes `wmma_w32` above while `head_dim = 64 / 256 / 512` cleanly falls
    // through here instead of dropping to scalar F32.
    if dev.supports_cmma8_f16_f32
        && prof_plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= cmma8_flash_attn_required_lds(head_dim)
        && n_heads > 0
        && n_kv_heads > 0
        && n_heads.is_multiple_of(n_kv_heads)
    {
        if head_dim == 512 && batch >= 8 {
            let x_cubes = batch.div_ceil(8) as u32;
            unsafe {
                flash_attention_prefill_cmma8_hd512_w32_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(x_cubes, n_heads as u32, 1),
                    CubeDim::new_1d(128),
                    q.as_arg(),
                    block_table.as_arg(),
                    k_cache.as_arg(),
                    v_cache.as_arg(),
                    sinks_buf.as_arg(),
                    out.as_arg(),
                    pos_start as u32,
                    batch as u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    block_size as u32,
                    row_stride_u32 as u32,
                    cfg.window_size as u32,
                    cfg.scale,
                    has_sinks,
                    kv_q8,
                );
            }
            dev.record_launch();
            return;
        }
        if batch >= 16 && (head_dim == 64 || head_dim == 128 || head_dim == 256) {
            let x_cubes = batch.div_ceil(16) as u32;
            unsafe {
                flash_attention_prefill_cmma8_w32_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(x_cubes, n_heads as u32, 1),
                    CubeDim::new_1d(128),
                    q.as_arg(),
                    block_table.as_arg(),
                    k_cache.as_arg(),
                    v_cache.as_arg(),
                    sinks_buf.as_arg(),
                    out.as_arg(),
                    pos_start as u32,
                    batch as u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    block_size as u32,
                    row_stride_u32 as u32,
                    cfg.window_size as u32,
                    cfg.scale,
                    has_sinks,
                    kv_q8,
                    head_dim,
                );
            }
            dev.record_launch();
            return;
        }
    }
    if batch >= 16
        && (head_dim == 64 || head_dim == 128 || head_dim == 256 || head_dim == 512)
        && dev.max_units_per_cube >= 256
        && dev.has_fixed_plane_dim(prof_plane_dim as u32)
        && (256usize).is_multiple_of(prof_plane_dim)
        && head_dim.is_multiple_of(4 * prof_plane_dim)
        && head_dim / (4 * prof_plane_dim) <= 4
    {
        let words_per_lane = (head_dim / (4 * prof_plane_dim)) as u32;
        let n_planes = 256 / prof_plane_dim;
        let q_per_wg = n_planes * 2;
        let x_cubes = batch.div_ceil(q_per_wg) as u32;
        unsafe {
            flash_attention_prefill_tiled_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(x_cubes, n_heads as u32, 1),
                CubeDim::new_1d(256),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                pos_start as u32,
                batch as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                row_stride_u32 as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                head_dim,
                words_per_lane,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 16
        && (head_dim == 64 || head_dim == 128)
        && dev.max_units_per_cube >= 256
        && dev.has_fixed_plane_dim(prof_plane_dim as u32)
        && (256usize).is_multiple_of(prof_plane_dim)
        && head_dim.is_multiple_of(prof_plane_dim)
        && (head_dim / prof_plane_dim) <= 4
    {
        let elems_per_lane = (head_dim / prof_plane_dim) as u32;
        let n_planes = 256 / prof_plane_dim;
        let q_per_wg = n_planes * 2;
        let x_cubes = batch.div_ceil(q_per_wg) as u32;
        unsafe {
            flash_attention_prefill_tiled_narrow_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(x_cubes, n_heads as u32, 1),
                CubeDim::new_1d(256),
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                pos_start as u32,
                batch as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                row_stride_u32 as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                head_dim,
                elems_per_lane,
            );
        }
        dev.record_launch();
        return;
    }
    let plane_dim = dev.plane_size_min as usize;
    let kv_span = (pos_start + 1).min(if cfg.window_size > 0 {
        cfg.window_size
    } else {
        usize::MAX
    });
    let owned_split: GpuBuffer;
    let eff_split_buf = if split_buf.is_some() {
        split_buf
    } else if batch == 1 && kv_span >= 128 {
        let splits_needed = if kv_span > 4096 {
            32usize
        } else if kv_span >= 1024 {
            16usize
        } else {
            8usize
        };
        owned_split = dev.empty_f32(n_heads * splits_needed * (head_dim + 2));
        Some(&owned_split)
    } else {
        None
    };
    if head_dim == 4 * plane_dim || head_dim == 8 * plane_dim || head_dim == 16 * plane_dim {
        let words_per_lane = (head_dim / (4 * plane_dim)) as u32;
        let split_pick = if batch == 1 && dev.profile.backend_name == "rocm-hip" && kv_span >= 256 {
            let want = if kv_span >= 512 && n_heads <= 32 {
                32usize
            } else {
                16usize
            };
            let row_elems = n_heads * (head_dim + 2);
            eff_split_buf.and_then(|sb| {
                [32usize, 16, 8, 4]
                    .into_iter()
                    .find(|&c| c <= want && sb.len >= c * row_elems)
                    .map(|c| (sb, c as u32))
            })
        } else if batch == 1 {
            choose_split_kv(kv_span, n_heads, head_dim, eff_split_buf)
        } else {
            None
        };
        if let Some((sb, split_kv)) = split_pick {
            launch_split_kv_pass1(
                dev,
                q,
                block_table,
                None,
                k_cache,
                v_cache,
                sinks_buf,
                sb,
                pos_start,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                row_stride_u32,
                cfg,
                has_sinks,
                kv_q8,
                words_per_lane,
                split_kv,
            );
            unsafe {
                flash_attention_split_reduce_exp2_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, 1, 1),
                    CubeDim::new_1d(dev.plane_size_min),
                    sb.as_arg(),
                    out.as_arg(),
                    n_heads as u32,
                    head_dim as u32,
                    words_per_lane,
                    split_kv,
                );
            }
            dev.record_launch();
            return;
        }
        if (dev.profile.backend_name == "rocm-hip"
            || (dev.profile.backend_name == "cuda"
                && dev.has_fixed_plane_dim(32)
                && !dev.is_capturing()))
            && (2..=8).contains(&batch)
            && n_heads > 0
            && n_kv_heads > 0
            && n_heads.is_multiple_of(n_kv_heads)
            && kv_span >= 256
            && batch * n_heads <= 256
            && words_per_lane <= 4
            && std::env::var_os("DUBU_DEV_NO_BATCHED_SPLIT_KV").is_none()
        {
            let split_kv = if batch <= 4 { 8u32 } else { 4u32 };
            launch_split_kv_batched(
                dev,
                q,
                block_table,
                block_table,
                k_cache,
                v_cache,
                sinks_buf,
                out,
                pos_start,
                batch,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                row_stride_u32,
                0,
                cfg,
                has_sinks,
                kv_q8,
                words_per_lane,
                split_kv,
                false,
            );
            return;
        }
        unsafe {
            flash_attention_plane_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, n_heads as u32, 1),
                CubeDim::new_1d(dev.plane_size_min),
                q.as_arg(),
                block_table.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                0u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                words_per_lane,
                false,
            );
        }
        dev.record_launch();
        return;
    }
    if plane_dim >= 32 && (head_dim == plane_dim || head_dim == 2 * plane_dim) {
        let elems_per_lane = (head_dim / plane_dim) as u32;
        if batch == 1
            && let Some((sb, split_kv)) = choose_split_kv(kv_span, n_heads, head_dim, eff_split_buf)
        {
            if elems_per_lane == 2u32
                && n_heads > 0
                && n_kv_heads > 0
                && n_heads.is_multiple_of(n_kv_heads)
                && (n_heads / n_kv_heads).is_multiple_of(4)
            {
                unsafe {
                    flash_attention_split_kv_gqa4_w64_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static((n_heads / 4) as u32, split_kv, 1),
                        CubeDim::new_1d(dev.plane_size_min),
                        q.as_arg(),
                        block_table.as_arg(),
                        k_cache.as_arg(),
                        v_cache.as_arg(),
                        sinks_buf.as_arg(),
                        sb.as_arg(),
                        pos_start as u32,
                        n_heads as u32,
                        n_kv_heads as u32,
                        head_dim as u32,
                        block_size as u32,
                        row_stride_u32 as u32,
                        cfg.window_size as u32,
                        cfg.scale,
                        has_sinks,
                        kv_q8,
                        split_kv,
                    );
                }
            } else {
                unsafe {
                    flash_attention_split_kv_narrow_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static(n_heads as u32, split_kv, 1),
                        CubeDim::new_1d(dev.plane_size_min),
                        q.as_arg(),
                        block_table.as_arg(),
                        k_cache.as_arg(),
                        v_cache.as_arg(),
                        sinks_buf.as_arg(),
                        sb.as_arg(),
                        pos_start as u32,
                        n_heads as u32,
                        n_kv_heads as u32,
                        head_dim as u32,
                        block_size as u32,
                        row_stride_u32 as u32,
                        cfg.window_size as u32,
                        cfg.scale,
                        has_sinks,
                        kv_q8,
                        elems_per_lane,
                        split_kv,
                    );
                }
            }
            dev.record_launch();
            unsafe {
                flash_attention_split_reduce_narrow_exp2_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, 1, 1),
                    CubeDim::new_1d(dev.plane_size_min),
                    sb.as_arg(),
                    out.as_arg(),
                    head_dim as u32,
                    elems_per_lane,
                    split_kv,
                );
            }
            dev.record_launch();
            return;
        }
        unsafe {
            flash_attention_plane_narrow_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, n_heads as u32, 1),
                CubeDim::new_1d(dev.plane_size_min),
                q.as_arg(),
                block_table.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                0u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                elems_per_lane,
                false,
            );
        }
        dev.record_launch();
        return;
    }
    let cpu = dev.profile.backend_name == "cpu";
    let cube_dim = if cpu {
        1
    } else {
        (head_dim as u32).max(dev.profile.plane_dim).min(256)
    };
    unsafe {
        flash_attention_ex_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            block_table.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            sinks_buf.as_arg(),
            out.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            0u32,
            cfg.window_size as u32,
            cfg.scale,
            has_sinks,
            kv_q8,
            false,
            if cpu { head_dim as u32 } else { 0 },
        );
    }
    dev.record_launch();
}
/// Multi-slot batched decode attention (`B <= MAX_SPEC_VERIFY_K`) reading per-slot `block_tables`
/// and `seq_lens`. Supports `F16`/`Q8_0` KV cache, sliding window, sinks, and `head_dim <= 512`.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_decode_batched(
    dev: &Device,
    q: &GpuBuffer,
    block_tables: &GpuBuffer,
    seq_lens: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    max_blocks: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    let has_sinks = cfg.sinks.is_some();
    let sinks_buf = cfg.sinks.unwrap_or(q);
    let plane_dim = dev.plane_size_min as usize;
    if plane_dim >= 8
        && (head_dim == 4 * plane_dim || head_dim == 8 * plane_dim || head_dim == 16 * plane_dim)
    {
        let words_per_lane = (head_dim / (4 * plane_dim)) as u32;
        if (dev.profile.backend_name == "rocm-hip"
            || (dev.profile.backend_name == "cuda"
                && dev.has_fixed_plane_dim(32)
                && !dev.is_capturing()))
            && (2..=8).contains(&batch)
            && n_heads > 0
            && n_kv_heads > 0
            && n_heads.is_multiple_of(n_kv_heads)
            && batch * n_heads <= 256
            && words_per_lane <= 4
            && std::env::var_os("DUBU_DEV_NO_BATCHED_SPLIT_KV").is_none()
        {
            let split_kv = if batch <= 4 { 8u32 } else { 4u32 };
            launch_split_kv_batched(
                dev,
                q,
                block_tables,
                seq_lens,
                k_cache,
                v_cache,
                sinks_buf,
                out,
                0,
                batch,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                row_stride_u32,
                max_blocks,
                cfg,
                has_sinks,
                kv_q8,
                words_per_lane,
                split_kv,
                true,
            );
            return;
        }
        unsafe {
            flash_attention_plane_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, n_heads as u32, 1),
                CubeDim::new_1d(dev.plane_size_min),
                q.as_arg(),
                block_tables.as_arg(),
                seq_lens.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                0u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                max_blocks as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                words_per_lane,
                true,
            );
        }
        dev.record_launch();
        return;
    }
    if plane_dim >= 8 && (head_dim == plane_dim || head_dim == 2 * plane_dim) {
        let elems_per_lane = (head_dim / plane_dim) as u32;
        unsafe {
            flash_attention_plane_narrow_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, n_heads as u32, 1),
                CubeDim::new_1d(dev.plane_size_min),
                q.as_arg(),
                block_tables.as_arg(),
                seq_lens.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                out.as_arg(),
                0u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                block_size as u32,
                row_stride_u32 as u32,
                max_blocks as u32,
                cfg.window_size as u32,
                cfg.scale,
                has_sinks,
                kv_q8,
                elems_per_lane,
                true,
            );
        }
        dev.record_launch();
        return;
    }
    let cpu = dev.profile.backend_name == "cpu";
    let cube_dim = if cpu {
        1
    } else {
        (head_dim as u32).max(dev.profile.plane_dim).min(256)
    };
    unsafe {
        flash_attention_ex_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            block_tables.as_arg(),
            seq_lens.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            sinks_buf.as_arg(),
            out.as_arg(),
            0u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            max_blocks as u32,
            cfg.window_size as u32,
            cfg.scale,
            has_sinks,
            kv_q8,
            true,
            if cpu { head_dim as u32 } else { 0 },
        );
    }
    dev.record_launch();
}
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_decode_q8_1(
    dev: &Device,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out_qs: &GpuBuffer,
    out_scales: &GpuBuffer,
    split_buf: Option<&GpuBuffer>,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) -> bool {
    let plane_dim = dev.plane_size_min as usize;
    if plane_dim < 8
        || (head_dim != 4 * plane_dim && head_dim != 8 * plane_dim && head_dim != 16 * plane_dim)
    {
        return false;
    }
    let has_sinks = cfg.sinks.is_some();
    let sinks_buf = cfg.sinks.unwrap_or(q);
    let words_per_lane = (head_dim / (4 * plane_dim)) as u32;
    let kv_span = (pos_start + 1).min(if cfg.window_size > 0 {
        cfg.window_size
    } else {
        usize::MAX
    });
    if let Some((sb, split_kv)) = choose_split_kv(kv_span, n_heads, head_dim, split_buf) {
        launch_split_kv_pass1(
            dev,
            q,
            block_table,
            None,
            k_cache,
            v_cache,
            sinks_buf,
            sb,
            pos_start,
            n_heads,
            n_kv_heads,
            head_dim,
            block_size,
            row_stride_u32,
            cfg,
            has_sinks,
            kv_q8,
            words_per_lane,
            split_kv,
        );
        unsafe {
            flash_attention_split_reduce_q8_1_exp2_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_heads as u32, 1, 1),
                CubeDim::new_1d(dev.plane_size_min),
                sb.as_arg(),
                out_qs.as_arg(),
                out_scales.as_arg(),
                head_dim as u32,
                words_per_lane,
                split_kv,
            );
        }
        dev.record_launch();
        return true;
    }

    unsafe {
        flash_attention_plane_q8_1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_heads as u32, 1, 1),
            CubeDim::new_1d(dev.plane_size_min),
            q.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            sinks_buf.as_arg(),
            out_qs.as_arg(),
            out_scales.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            cfg.window_size as u32,
            cfg.scale,
            has_sinks,
            kv_q8,
            words_per_lane,
        );
    }
    dev.record_launch();
    true
}
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_with_split_indirect(
    dev: &Device,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    pos_buf: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out: &GpuBuffer,
    split_buf: &GpuBuffer,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
) {
    let plane_dim = dev.plane_size_min as usize;
    assert!(
        plane_dim == 32 && matches!(head_dim, 64 | 128 | 256),
        "flash_attention_with_split_indirect requires plane_dim=32 and head_dim in {{64,128,256}}"
    );
    let words_per_lane = (head_dim / (4 * plane_dim)).max(1) as u32;
    let split_kv = 8u32;
    assert!(
        split_buf.len >= n_heads * (split_kv as usize) * (head_dim + 2),
        "split_buf too small for indirect split_kv=8"
    );
    let cfg = AttnConfig::standard(head_dim);
    launch_split_kv_pass1(
        dev,
        q,
        block_table,
        Some(pos_buf),
        k_cache,
        v_cache,
        q,
        split_buf,
        0,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        row_stride_u32,
        cfg,
        false,
        kv_q8,
        words_per_lane,
        split_kv,
    );
    unsafe {
        flash_attention_split_reduce_exp2_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_heads as u32, 1, 1),
            CubeDim::new_1d(dev.plane_size_min),
            split_buf.as_arg(),
            out.as_arg(),
            n_heads as u32,
            head_dim as u32,
            words_per_lane,
            split_kv,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn flash_attention_with_split(
    dev: &Device,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out: &GpuBuffer,
    split_buf: Option<&GpuBuffer>,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
) {
    flash_attention_ex_with_split(
        dev,
        q,
        block_table,
        k_cache,
        v_cache,
        out,
        split_buf,
        pos_start,
        batch,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        row_stride_u32,
        kv_q8,
        AttnConfig::standard(head_dim),
    );
}
#[allow(clippy::too_many_arguments)]
pub fn flash_attention(
    dev: &Device,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
) {
    flash_attention_ex(
        dev,
        q,
        block_table,
        k_cache,
        v_cache,
        out,
        pos_start,
        batch,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        row_stride_u32,
        kv_q8,
        AttnConfig::standard(head_dim),
    );
}
