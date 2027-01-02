//! Apple Silicon (`metal-native`) register-only GQA-grouped Wave32 Split-K Flash-Decoding
//! and `cmma8` (`8x8x8`, `<= 32 KiB` threadgroup memory) tiled prefill attention kernels for
//! Hadamard-rotated KV caches (`KV_Q4_H`, `K4V3`, and `K4V2`).

use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use half::f16;

use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::quant::unpack_ue5m3;

pub(super) const LOG2_E: f32 = core::f32::consts::LOG2_E;

/// Exact threadgroup (shared) memory footprint in bytes of
/// [`flash_attention_kv_rot_prefill_cmma8_hd128_kernel`] (`26,048 B = 25.44 KiB <= 32 KiB`).
pub const METAL_KV_ROT_PREFILL_CMMA8_SHMEM_BYTES: usize =
    (16 * 136 + 128 * 36 + 16 * 32) * 2 + (16 * 128 + 16 * 32 + 4 * 64 + 16 * 3) * 4;

/// Exact threadgroup (shared) memory footprint in bytes of
/// [`flash_attention_kv_rot_prefill_cmma8_hd256_512_kernel`] for `head_dim == 256`
/// (`22,240 B = 21.72 KiB <= 32 KiB`).
pub const METAL_KV_ROT_PREFILL_CMMA8_HD256_SHMEM_BYTES: usize =
    (8 * 136 + 128 * 36 + 8 * 32) * 2 + (8 * 256 + 8 * 32 + 4 * 64 + 8 * 3) * 4;

/// Exact threadgroup (shared) memory footprint in bytes of
/// [`flash_attention_kv_rot_prefill_cmma8_hd256_512_kernel`] for `head_dim == 512`
/// (`30,432 B = 29.72 KiB <= 32 KiB`).
pub const METAL_KV_ROT_PREFILL_CMMA8_HD512_SHMEM_BYTES: usize =
    (8 * 136 + 128 * 36 + 8 * 32) * 2 + (8 * 512 + 8 * 32 + 4 * 64 + 8 * 3) * 4;

#[cube]
#[inline]
pub(super) fn u4_to_signed_f32_magic(nib: u32) -> f32 {
    f32::reinterpret(0x4B00_0000u32 | nib) - 8388616.0f32
}

#[cube]
#[inline]
pub(super) fn metal_kv_q3_centroid(code: u32) -> f32 {
    let sign_pos = (code & 4u32) != 0u32;
    let mag_idx = select(sign_pos, code & 3u32, 3u32 - (code & 3u32));
    let m01 = select(mag_idx == 0u32, 0.2451f32, 0.7560f32);
    let m23 = select(mag_idx == 2u32, 1.3440f32, 2.1519f32);
    let mag = select(mag_idx < 2u32, m01, m23);
    select(sign_pos, mag, -mag)
}

#[cube]
#[inline]
pub(super) fn metal_kv_q2_centroid(code: u32) -> f32 {
    let sign_pos = (code & 2u32) != 0u32;
    let is_outer = (code == 0u32) || (code == 3u32);
    let mag = select(is_outer, 1.5104f32, 0.4528f32);
    select(sign_pos, mag, -mag)
}

#[cfg(test)]
pub static TEST_BYPASS_KV_ATTN: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
pub static TEST_KV_GQA_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn kv_attn_override() -> Option<&'static str> {
    static MODE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    MODE.get_or_init(|| {
        std::env::var("DUBU_METAL_KV_ATTN")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
    })
    .as_deref()
}

#[inline]
fn kv_attn_enabled() -> bool {
    #[cfg(test)]
    if TEST_BYPASS_KV_ATTN.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    !matches!(kv_attn_override(), Some("0") | Some("off"))
}

/// Choose the optimal GQA query-head grouping for register-only Wave32 rotated KV attention.
#[inline]
pub fn select_metal_kv_gqa_group(_head_dim: usize, gqa: usize) -> usize {
    #[cfg(test)]
    let max_grp = {
        let ov = TEST_KV_GQA_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
        if matches!(ov, 1 | 2 | 4) {
            ov
        } else {
            match kv_attn_override() {
                Some("gqa1") => 1usize,
                Some("gqa2") => 2usize,
                Some("gqa4") => 4usize,
                _ => 4usize,
            }
        }
    };
    #[cfg(not(test))]
    let max_grp = match kv_attn_override() {
        Some("gqa1") => 1usize,
        Some("gqa2") => 2usize,
        Some("gqa4") => 4usize,
        // Guarded uniform rescaling eliminates live `al0..al3` registers across the V loop,
        // allowing `gqa_grp = 4` across `hd = 128, 256, 512` (cutting KV DRAM reads 4x;
        // live Apple M4 A/B confirms 4.41x-4.85x on Gemma 4 31B global hd=512 gqa=8 layers).
        _ => 4usize,
    };
    if max_grp >= 4 && gqa.is_multiple_of(4) {
        4
    } else if max_grp >= 2 && gqa.is_multiple_of(2) {
        2
    } else {
        1
    }
}

mod decode;
mod prefill_hd128;
mod prefill_hd256_512;

pub use decode::{
    flash_attention_kv_rot_metal_gqa_kernel, flash_attention_kv_rot_reduce_metal_kernel,
};
pub use prefill_hd128::flash_attention_kv_rot_prefill_cmma8_hd128_kernel;
pub use prefill_hd256_512::flash_attention_kv_rot_prefill_cmma8_hd256_512_kernel;

/// Launch the Apple Silicon `cmma8` (`8x8x8`) tiled prefill kernel for rotated KV caches
/// (`KV_Q4_H`, `K4V3`, `K4V2`) across `head_dim in {128, 256, 512}`.
#[allow(clippy::too_many_arguments)]
pub fn try_flash_attention_kv_rot_metal_prefill(
    dev: &Device,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out_rot: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    k_row_stride_u32: usize,
    v_row_stride_u32: usize,
    scale: f32,
    window_size: usize,
    sinks: Option<&GpuBuffer>,
    v_bits: u32,
) -> bool {
    if !kv_attn_enabled()
        || dev.profile.backend_name != "metal-native"
        || !dev.supports_cmma8_f16_f32
        || dev.profile.plane_dim != 32
        || !matches!(v_bits, 2..=4)
        || n_kv_heads == 0
        || !n_heads.is_multiple_of(n_kv_heads)
    {
        return false;
    }
    let sink_buf = sinks.unwrap_or(q_rot);
    let has_sinks = sinks.is_some();
    if head_dim == 128 {
        if batch < 16 || dev.profile.max_shared_mem_bytes < METAL_KV_ROT_PREFILL_CMMA8_SHMEM_BYTES {
            return false;
        }
        unsafe {
            flash_attention_kv_rot_prefill_cmma8_hd128_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch.div_ceil(16) as u32, n_heads as u32, 1),
                CubeDim::new_1d(128),
                q_rot.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sink_buf.as_arg(),
                out_rot.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                k_row_stride_u32 as u32,
                v_row_stride_u32 as u32,
                window_size as u32,
                scale,
                batch as u32,
                v_bits,
                has_sinks,
            );
        }
        dev.record_launch();
        return true;
    }
    if matches!(head_dim, 256 | 512) && batch >= 8 {
        let req_shmem = if head_dim == 256 {
            METAL_KV_ROT_PREFILL_CMMA8_HD256_SHMEM_BYTES
        } else {
            METAL_KV_ROT_PREFILL_CMMA8_HD512_SHMEM_BYTES
        };
        if dev.profile.max_shared_mem_bytes < req_shmem {
            return false;
        }
        let hd_chunks = head_dim / 128;
        unsafe {
            flash_attention_kv_rot_prefill_cmma8_hd256_512_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch.div_ceil(8) as u32, n_heads as u32, 1),
                CubeDim::new_1d(128),
                q_rot.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sink_buf.as_arg(),
                out_rot.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                k_row_stride_u32 as u32,
                v_row_stride_u32 as u32,
                window_size as u32,
                scale,
                batch as u32,
                hd_chunks,
                v_bits,
                has_sinks,
            );
        }
        dev.record_launch();
        return true;
    }
    false
}

/// Launch the register-only (`0 B` shmem) GQA-grouped Wave32 Metal rotated KV attention kernel
/// for `KV_Q4_H` (`v_bits = 4`), `K4V3` (`v_bits = 3`), or `K4V2` (`v_bits = 2`) across
/// `head_dim in {128, 256, 512}`.
///
/// When `n_splits <= 1`, writes normalized output directly to `out_rot` in a single pass with
/// zero scratch buffers and zero reduction launch.
#[allow(clippy::too_many_arguments)]
pub fn try_flash_attention_kv_rot_metal_decode(
    dev: &Device,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    partial_out: Option<&GpuBuffer>,
    partial_ml: Option<&GpuBuffer>,
    out_rot: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    k_row_stride_u32: usize,
    v_row_stride_u32: usize,
    scale: f32,
    n_splits: usize,
    window_size: usize,
    sinks: Option<&GpuBuffer>,
    v_bits: u32,
) -> bool {
    if !kv_attn_enabled()
        || dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || !matches!(head_dim, 128 | 256 | 512)
        || !matches!(v_bits, 2..=4)
        || n_kv_heads == 0
        || !n_heads.is_multiple_of(n_kv_heads)
    {
        return false;
    }

    // For `KV_Q4_H` (`v_bits == 4`) Split-K at `head_dim == 128`, `q4h.rs` already provides a
    // dedicated explicit-register GQA kernel (`0.244 ms` on Apple M4); delegate that case to it
    // while using our register-only GQA kernel for `n_splits == 1` direct decode, `hd = 256/512`,
    // and all asymmetric `K4V3`/`K4V2` decode shapes.
    if head_dim == 128 && v_bits == 4 && n_splits >= 2 {
        return false;
    }

    let n_blk = head_dim / 32;
    let gqa = n_heads / n_kv_heads;
    let gqa_grp = select_metal_kv_gqa_group(head_dim, gqa);
    let sink_buf = sinks.unwrap_or(q_rot);
    let has_sinks = sinks.is_some();

    if n_splits >= 2
        && out_rot.len.is_multiple_of(4)
        && let (Some(p_out), Some(p_ml)) = (partial_out, partial_ml)
        && p_out.len.is_multiple_of(4)
    {
        let pack_splits = if n_splits >= 4 && n_splits.is_multiple_of(4) {
            4usize
        } else if n_splits >= 2 && n_splits.is_multiple_of(2) {
            2usize
        } else {
            1usize
        };
        unsafe {
            flash_attention_kv_rot_metal_gqa_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(
                    batch as u32,
                    (n_heads / gqa_grp) as u32,
                    (n_splits / pack_splits) as u32,
                ),
                CubeDim::new_1d((pack_splits * 32) as u32),
                q_rot.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sink_buf.as_arg(),
                p_out.as_arg(),
                p_ml.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                k_row_stride_u32 as u32,
                v_row_stride_u32 as u32,
                window_size as u32,
                scale,
                n_splits as u32,
                n_blk,
                gqa_grp,
                v_bits,
                has_sinks,
                false,
                pack_splits,
            );
            flash_attention_kv_rot_reduce_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, n_heads as u32, 1),
                CubeDim::new_1d(32),
                p_out.as_vec4_arg(),
                p_ml.as_arg(),
                out_rot.as_vec4_arg(),
                n_heads as u32,
                head_dim as u32,
                n_splits as u32,
            );
        }
        dev.record_launch();
        dev.record_launch();
        true
    } else {
        unsafe {
            flash_attention_kv_rot_metal_gqa_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, (n_heads / gqa_grp) as u32, 1),
                CubeDim::new_1d(32),
                q_rot.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sink_buf.as_arg(),
                out_rot.as_arg(),
                out_rot.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                k_row_stride_u32 as u32,
                v_row_stride_u32 as u32,
                window_size as u32,
                scale,
                1u32,
                n_blk,
                gqa_grp,
                v_bits,
                has_sinks,
                true,
                1usize,
            );
        }
        dev.record_launch();
        true
    }
}
