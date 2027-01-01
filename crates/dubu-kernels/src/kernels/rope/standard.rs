use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{f32_to_f16_bits, pack_f16_pair};

use super::*;

/// Standalone in-place RoPE (supports partial, offset, inverse `derope`, and custom frequencies).
mod dispatch;
mod kv_only_qsa;
pub use dispatch::fused_qwen4_qsa_qkv_norm_rope_kv_write;
pub use dispatch::fused_qwen4_qsa_qkv_norm_rope_kv_write_batched;
pub use dispatch::fused_rope_kv_write;
pub use dispatch::fused_rope_kv_write_ex;
pub use dispatch::fused_rope_kv_write_ex_batched;
pub use dispatch::fused_rope_kv_write_indirect;
pub use dispatch::fused_rope_kv_write_packed_qkv;
pub use dispatch::fused_rope_kv_write_packed_qkv_batched;
pub use dispatch::kv_write_only;
pub use dispatch::kv_write_tied_only;
pub use dispatch::rms_norm_rope_inplace;
pub use dispatch::rms_norm_rope_inplace_batched;
pub use dispatch::rope_apply_inplace;
pub use dispatch::rope_apply_inplace_strided;
pub(super) use kv_only_qsa::fused_qwen4_qsa_qkv_norm_rope_kv_write_kernel;
pub(super) use kv_only_qsa::kv_write_only_kernel;
pub(super) use kv_only_qsa::kv_write_tied_only_kernel;

#[cube(launch_unchecked)]
pub(super) fn rope_apply_inplace_kernel(
    buf: &mut [f32],
    custom_freqs: &[f32],
    pos_start: u32,
    pos_stride: u32,
    n_heads: u32,
    head_dim: u32,
    rot_dim: u32,
    rope_offset: u32,
    theta: f32,
    #[comptime] neox: bool,
    #[comptime] inverse: bool,
    #[comptime] has_custom_freqs: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let pos = pos_start + (b as u32) * pos_stride;
    let base = (b * nh + h) * hd;

    let mut sh = Shared::<[f32]>::new_slice(MAX_HD);
    let mut i = tid;
    while i < hd {
        sh[i] = buf[base + i];
        i += cdim;
    }
    sync_cube();

    let mut j = tid;
    while j < hd {
        let val = sh[j];
        buf[base + j] = apply_rope_elem(
            j,
            val,
            &sh,
            pos,
            rot_dim,
            rope_offset,
            theta,
            custom_freqs,
            neox,
            inverse,
            has_custom_freqs,
        );
        j += cdim;
    }
}

#[cube(launch_unchecked)]
pub(super) fn rms_norm_rope_inplace_kernel(
    buf: &mut [f32],
    norm_w: &[f32],
    custom_freqs: &[f32],
    positions: &[u32],
    pos_start: u32,
    pos_stride: u32,
    n_heads: u32,
    head_dim: u32,
    rot_dim: u32,
    rope_offset: u32,
    theta: f32,
    rms_eps: f32,
    #[comptime] neox: bool,
    #[comptime] inverse: bool,
    #[comptime] has_custom_freqs: bool,
    #[comptime] batched_seqs: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let pos = if batched_seqs {
        positions[b]
    } else {
        pos_start + (b as u32) * pos_stride
    };
    let base = (b * nh + h) * hd;

    let mut sh = Shared::<[f32]>::new_slice(MAX_HD);
    let mut local_ss = 0.0f32;
    let mut i = tid;
    while i < hd {
        let v = buf[base + i];
        sh[i] = v;
        local_ss += v * v;
        i += cdim;
    }

    let plane_ss = plane_sum(local_ss);
    let mut red = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        red[PLANE_POS as usize] = plane_ss;
    }
    sync_cube();

    let n_planes = cdim / (PLANE_DIM as usize);
    let mut total_ss = 0.0f32;
    for p in 0..n_planes {
        total_ss += red[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_ss / f32::cast_from(head_dim) + rms_eps);

    let mut i2 = tid;
    while i2 < hd {
        sh[i2] = sh[i2] * inv_rms * norm_w[i2];
        i2 += cdim;
    }
    sync_cube();

    let mut j = tid;
    while j < hd {
        let val = sh[j];
        buf[base + j] = apply_rope_elem(
            j,
            val,
            &sh,
            pos,
            rot_dim,
            rope_offset,
            theta,
            custom_freqs,
            neox,
            inverse,
            has_custom_freqs,
        );
        j += cdim;
    }
}

/// Extended fused (optional QK-RMSNorm, optional weightless V-RMSNorm) + partial/offset/custom RoPE + KV Cache Write.
/// Supports `head_dim <= 512`.
#[cube(launch_unchecked)]
pub(super) fn fused_rope_kv_write_ex_kernel(
    q: &mut [f32],
    k: &mut [f32],
    v: &[f32],
    q_norm_w: &[f32],
    k_norm_w: &[f32],
    custom_freqs: &[f32],
    block_table: &[u32],
    positions: &[u32],
    k_cache: &mut [u32],
    v_cache: &mut [u32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rot_dim: u32,
    rope_offset: u32,
    block_size: u32,
    row_stride_u32: u32,
    bt_stride: u32,
    rope_theta: f32,
    rms_eps: f32,
    #[comptime] neox: bool,
    #[comptime] inverse: bool,
    #[comptime] has_custom_freqs: bool,
    #[comptime] has_q_norm: bool,
    #[comptime] has_k_norm: bool,
    #[comptime] v_rms_norm: bool,
    #[comptime] tie_k_v: bool,
    #[comptime] write_kv: bool,
    #[comptime] kv_q8: bool,
    #[comptime] batched_seqs: bool,
    #[comptime] cpu: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let pos = if batched_seqs {
        positions[b]
    } else {
        pos_start + (b as u32)
    };

    let mut sh_q = Shared::<[f32]>::new_slice(MAX_HD);
    let mut sh_k = Shared::<[f32]>::new_slice(MAX_HD);
    let mut sh_v = Shared::<[f32]>::new_slice(MAX_HD);

    // Load Q, K, V into shared memory (zero outside valid head range).
    let mut i = tid;
    while i < hd {
        sh_q[i] = if h < nh {
            q[(b * nh + h) * hd + i]
        } else {
            0.0f32
        };
        sh_k[i] = if h < nkv {
            k[(b * nkv + h) * hd + i]
        } else {
            0.0f32
        };
        sh_v[i] = if h < nkv {
            if tie_k_v {
                sh_k[i]
            } else {
                v[(b * nkv + h) * hd + i]
            }
        } else {
            0.0f32
        };
        i += cdim;
    }
    sync_cube();

    if has_q_norm {
        let mut local_q = 0.0f32;
        let mut j = tid;
        while j < hd {
            let qv = sh_q[j];
            local_q += qv * qv;
            j += cdim;
        }
        let plane_q = plane_sum(local_q);
        let mut red_q = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
        if UNIT_POS_PLANE == 0u32 {
            red_q[PLANE_POS as usize] = plane_q;
        }
        sync_cube();

        let n_planes = cdim / (PLANE_DIM as usize);
        let mut ss_q = 0.0f32;
        for p in 0..n_planes {
            ss_q += red_q[p];
        }
        let inv_q = 1.0f32 / f32::sqrt(ss_q / f32::cast_from(head_dim) + rms_eps);
        let mut j2 = tid;
        while j2 < hd {
            sh_q[j2] = sh_q[j2] * inv_q * q_norm_w[j2];
            j2 += cdim;
        }
        sync_cube();
    }
    if has_k_norm {
        let mut local_k = 0.0f32;
        let mut j = tid;
        while j < hd {
            let kv = sh_k[j];
            local_k += kv * kv;
            j += cdim;
        }
        let plane_k = plane_sum(local_k);
        let mut red_k = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
        if UNIT_POS_PLANE == 0u32 {
            red_k[PLANE_POS as usize] = plane_k;
        }
        sync_cube();

        let n_planes = cdim / (PLANE_DIM as usize);
        let mut ss_k = 0.0f32;
        for p in 0..n_planes {
            ss_k += red_k[p];
        }
        let inv_k = 1.0f32 / f32::sqrt(ss_k / f32::cast_from(head_dim) + rms_eps);
        let mut j2 = tid;
        while j2 < hd {
            sh_k[j2] = sh_k[j2] * inv_k * k_norm_w[j2];
            j2 += cdim;
        }
        sync_cube();
    }

    if v_rms_norm {
        let mut local_v = 0.0f32;
        let mut j = tid;
        while j < hd {
            let vv = sh_v[j];
            local_v += vv * vv;
            j += cdim;
        }
        let plane_v = plane_sum(local_v);
        let mut red_v = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
        if UNIT_POS_PLANE == 0u32 {
            red_v[PLANE_POS as usize] = plane_v;
        }
        sync_cube();

        let n_planes = cdim / (PLANE_DIM as usize);
        let mut ss_v = 0.0f32;
        for p in 0..n_planes {
            ss_v += red_v[p];
        }
        let inv_v = 1.0f32 / f32::sqrt(ss_v / f32::cast_from(head_dim) + rms_eps);
        let mut j2 = tid;
        while j2 < hd {
            sh_v[j2] = sh_v[j2] * inv_v;
            j2 += cdim;
        }
        sync_cube();
    }

    // Apply RoPE into global Q/K, and store rotated K back into sh_k for KV write.
    let mut k_rot0 = 0.0f32;
    let mut k_rot1 = 0.0f32;
    let has_hi = !cpu && tid + cdim < hd;
    if cpu {
        // One CPU lane owns the head. Preserve both inputs of every rotation
        // until the entire head is written, then reuse K for cache packing.
        for d in 0..hd {
            if h < nh {
                q[(b * nh + h) * hd + d] = apply_rope_elem(
                    d,
                    sh_q[d],
                    &sh_q,
                    pos,
                    rot_dim,
                    rope_offset,
                    rope_theta,
                    custom_freqs,
                    neox,
                    inverse,
                    has_custom_freqs,
                );
            }
            if h < nkv {
                k[(b * nkv + h) * hd + d] = apply_rope_elem(
                    d,
                    sh_k[d],
                    &sh_k,
                    pos,
                    rot_dim,
                    rope_offset,
                    rope_theta,
                    custom_freqs,
                    neox,
                    inverse,
                    has_custom_freqs,
                );
            }
        }
    } else if tid < hd {
        let q_rot = apply_rope_elem(
            tid,
            sh_q[tid],
            &sh_q,
            pos,
            rot_dim,
            rope_offset,
            rope_theta,
            custom_freqs,
            neox,
            inverse,
            has_custom_freqs,
        );
        if h < nh {
            q[(b * nh + h) * hd + tid] = q_rot;
        }
        k_rot0 = apply_rope_elem(
            tid,
            sh_k[tid],
            &sh_k,
            pos,
            rot_dim,
            rope_offset,
            rope_theta,
            custom_freqs,
            neox,
            inverse,
            has_custom_freqs,
        );
        if h < nkv {
            k[(b * nkv + h) * hd + tid] = k_rot0;
        }
    }
    if has_hi {
        let d1 = tid + cdim;
        let q_rot1 = apply_rope_elem(
            d1,
            sh_q[d1],
            &sh_q,
            pos,
            rot_dim,
            rope_offset,
            rope_theta,
            custom_freqs,
            neox,
            inverse,
            has_custom_freqs,
        );
        if h < nh {
            q[(b * nh + h) * hd + d1] = q_rot1;
        }
        k_rot1 = apply_rope_elem(
            d1,
            sh_k[d1],
            &sh_k,
            pos,
            rot_dim,
            rope_offset,
            rope_theta,
            custom_freqs,
            neox,
            inverse,
            has_custom_freqs,
        );
        if h < nkv {
            k[(b * nkv + h) * hd + d1] = k_rot1;
        }
    }
    sync_cube();

    if write_kv {
        if cpu {
            if h < nkv {
                for d in 0..hd {
                    sh_k[d] = k[(b * nkv + h) * hd + d];
                }
            }
        } else if tid < hd {
            sh_k[tid] = k_rot0;
        }
        if has_hi {
            sh_k[tid + cdim] = k_rot1;
        }
        sync_cube();

        if h < nkv {
            let blk_idx = (pos / block_size) as usize;
            let slot = (pos % block_size) as usize;
            let bt_base = if batched_seqs {
                b * (bt_stride as usize)
            } else {
                usize::new(0i64)
            };
            let phys_blk = block_table[bt_base + blk_idx] as usize;
            let cache_base =
                ((phys_blk * (block_size as usize) + slot) * nkv + h) * (row_stride_u32 as usize);

            if !kv_q8 {
                let half_d = hd / 2usize;
                let mut w_idx = tid;
                while w_idx < half_d {
                    let d0 = w_idx * 2usize;
                    k_cache[cache_base + w_idx] = pack_f16_pair(sh_k[d0], sh_k[d0 + 1usize]);
                    v_cache[cache_base + w_idx] = pack_f16_pair(sh_v[d0], sh_v[d0 + 1usize]);
                    w_idx += cdim;
                }
            } else {
                let n_sub = hd / 32usize;
                let mut sub_idx = tid;
                while sub_idx < n_sub {
                    let sub_base = sub_idx * 32usize;
                    let mut k_max = 0.0f32;
                    let mut v_max = 0.0f32;
                    for si in 0..32usize {
                        k_max = f32::max(k_max, f32::abs(sh_k[sub_base + si]));
                        v_max = f32::max(v_max, f32::abs(sh_v[sub_base + si]));
                    }
                    let kd = select(k_max > 0.0f32, k_max / 127.0f32, 0.0f32);
                    let vd = select(v_max > 0.0f32, v_max / 127.0f32, 0.0f32);
                    let ikd = select(kd > 0.0f32, 1.0f32 / kd, 0.0f32);
                    let ivd = select(vd > 0.0f32, 1.0f32 / vd, 0.0f32);

                    let dst_sub = cache_base + sub_idx * 9usize;
                    k_cache[dst_sub] = f32_to_f16_bits(kd);
                    v_cache[dst_sub] = f32_to_f16_bits(vd);

                    for w in 0..8usize {
                        let mut kw = 0u32;
                        let mut vw = 0u32;
                        #[unroll]
                        for bi in 0..4usize {
                            let kq_f = f32::round(sh_k[sub_base + w * 4usize + bi] * ikd);
                            let vq_f = f32::round(sh_v[sub_base + w * 4usize + bi] * ivd);
                            let kq_c = f32::min(f32::max(kq_f, -127.0f32), 127.0f32);
                            let vq_c = f32::min(f32::max(vq_f, -127.0f32), 127.0f32);
                            let k_u8 = u32::cast_from(select(kq_c < 0.0f32, kq_c + 256.0f32, kq_c))
                                & 0xFFu32;
                            let v_u8 = u32::cast_from(select(vq_c < 0.0f32, vq_c + 256.0f32, vq_c))
                                & 0xFFu32;
                            kw = kw | (k_u8 << ((bi * 8usize) as u32));
                            vw = vw | (v_u8 << ((bi * 8usize) as u32));
                        }
                        k_cache[dst_sub + 1usize + w] = kw;
                        v_cache[dst_sub + 1usize + w] = vw;
                    }
                    sub_idx += cdim;
                }
            }
        }
    }
}

/// Fused QK-RMSNorm + V-RMSNorm + RoPE + KV Cache Write reading packed `[batch, (nh+nkv+nkv)*hd]` QKV output.
/// Writes rotated `Q` to `q_out` without modifying read-only `qkv`, enabling merged `wqkv` projection.
#[cube(launch_unchecked)]
pub(super) fn fused_rope_kv_write_packed_qkv_kernel(
    qkv: &[f32],
    q_out: &mut [f32],
    q_norm_w: &[f32],
    k_norm_w: &[f32],
    custom_freqs: &[f32],
    block_table: &[u32],
    positions: &[u32],
    k_cache: &mut [u32],
    v_cache: &mut [u32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rot_dim: u32,
    rope_offset: u32,
    block_size: u32,
    row_stride_u32: u32,
    qkv_stride: u32,
    bt_stride: u32,
    rope_theta: f32,
    rms_eps: f32,
    #[comptime] neox: bool,
    #[comptime] inverse: bool,
    #[comptime] has_custom_freqs: bool,
    #[comptime] has_q_norm: bool,
    #[comptime] has_k_norm: bool,
    #[comptime] v_rms_norm: bool,
    #[comptime] tie_k_v: bool,
    #[comptime] write_kv: bool,
    #[comptime] kv_q8: bool,
    #[comptime] batched_seqs: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let pos = if batched_seqs {
        positions[b]
    } else {
        pos_start + (b as u32)
    };
    let row_qkv = b * (qkv_stride as usize);

    let mut sh_q = Shared::<[f32]>::new_slice(MAX_HD);
    let mut sh_k = Shared::<[f32]>::new_slice(MAX_HD);
    let mut sh_v = Shared::<[f32]>::new_slice(MAX_HD);

    let mut i = tid;
    while i < hd {
        sh_q[i] = if h < nh {
            qkv[row_qkv + h * hd + i]
        } else {
            0.0f32
        };
        sh_k[i] = if h < nkv {
            qkv[row_qkv + nh * hd + h * hd + i]
        } else {
            0.0f32
        };
        sh_v[i] = if h < nkv {
            if tie_k_v {
                sh_k[i]
            } else {
                qkv[row_qkv + (nh + nkv) * hd + h * hd + i]
            }
        } else {
            0.0f32
        };
        i += cdim;
    }
    sync_cube();

    if has_q_norm {
        let mut local_q = 0.0f32;
        let mut j = tid;
        while j < hd {
            let qv = sh_q[j];
            local_q += qv * qv;
            j += cdim;
        }
        let plane_q = plane_sum(local_q);
        let mut red_q = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
        if UNIT_POS_PLANE == 0u32 {
            red_q[PLANE_POS as usize] = plane_q;
        }
        sync_cube();

        let n_planes = cdim / (PLANE_DIM as usize);
        let mut ss_q = 0.0f32;
        for p in 0..n_planes {
            ss_q += red_q[p];
        }
        let inv_q = 1.0f32 / f32::sqrt(ss_q / f32::cast_from(head_dim) + rms_eps);
        let mut j2 = tid;
        while j2 < hd {
            sh_q[j2] = sh_q[j2] * inv_q * q_norm_w[j2];
            j2 += cdim;
        }
        sync_cube();
    }
    if has_k_norm {
        let mut local_k = 0.0f32;
        let mut j = tid;
        while j < hd {
            let kv = sh_k[j];
            local_k += kv * kv;
            j += cdim;
        }
        let plane_k = plane_sum(local_k);
        let mut red_k = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
        if UNIT_POS_PLANE == 0u32 {
            red_k[PLANE_POS as usize] = plane_k;
        }
        sync_cube();

        let n_planes = cdim / (PLANE_DIM as usize);
        let mut ss_k = 0.0f32;
        for p in 0..n_planes {
            ss_k += red_k[p];
        }
        let inv_k = 1.0f32 / f32::sqrt(ss_k / f32::cast_from(head_dim) + rms_eps);
        let mut j2 = tid;
        while j2 < hd {
            sh_k[j2] = sh_k[j2] * inv_k * k_norm_w[j2];
            j2 += cdim;
        }
        sync_cube();
    }

    if v_rms_norm {
        let mut local_v = 0.0f32;
        let mut j = tid;
        while j < hd {
            let vv = sh_v[j];
            local_v += vv * vv;
            j += cdim;
        }
        let plane_v = plane_sum(local_v);
        let mut red_v = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
        if UNIT_POS_PLANE == 0u32 {
            red_v[PLANE_POS as usize] = plane_v;
        }
        sync_cube();

        let n_planes = cdim / (PLANE_DIM as usize);
        let mut ss_v = 0.0f32;
        for p in 0..n_planes {
            ss_v += red_v[p];
        }
        let inv_v = 1.0f32 / f32::sqrt(ss_v / f32::cast_from(head_dim) + rms_eps);
        let mut j2 = tid;
        while j2 < hd {
            sh_v[j2] = sh_v[j2] * inv_v;
            j2 += cdim;
        }
        sync_cube();
    }

    let mut k_rot0 = 0.0f32;
    let mut k_rot1 = 0.0f32;
    let has_hi = tid + cdim < hd;
    if tid < hd {
        let q_rot = apply_rope_elem(
            tid,
            sh_q[tid],
            &sh_q,
            pos,
            rot_dim,
            rope_offset,
            rope_theta,
            custom_freqs,
            neox,
            inverse,
            has_custom_freqs,
        );
        if h < nh {
            q_out[(b * nh + h) * hd + tid] = q_rot;
        }
        k_rot0 = apply_rope_elem(
            tid,
            sh_k[tid],
            &sh_k,
            pos,
            rot_dim,
            rope_offset,
            rope_theta,
            custom_freqs,
            neox,
            inverse,
            has_custom_freqs,
        );
    }
    if has_hi {
        let d1 = tid + cdim;
        let q_rot1 = apply_rope_elem(
            d1,
            sh_q[d1],
            &sh_q,
            pos,
            rot_dim,
            rope_offset,
            rope_theta,
            custom_freqs,
            neox,
            inverse,
            has_custom_freqs,
        );
        if h < nh {
            q_out[(b * nh + h) * hd + d1] = q_rot1;
        }
        k_rot1 = apply_rope_elem(
            d1,
            sh_k[d1],
            &sh_k,
            pos,
            rot_dim,
            rope_offset,
            rope_theta,
            custom_freqs,
            neox,
            inverse,
            has_custom_freqs,
        );
    }
    sync_cube();

    if write_kv {
        if tid < hd {
            sh_k[tid] = k_rot0;
        }
        if has_hi {
            sh_k[tid + cdim] = k_rot1;
        }
        sync_cube();

        if h < nkv {
            let blk_idx = (pos / block_size) as usize;
            let slot = (pos % block_size) as usize;
            let bt_base = if batched_seqs {
                b * (bt_stride as usize)
            } else {
                usize::new(0i64)
            };
            let phys_blk = block_table[bt_base + blk_idx] as usize;
            let cache_base =
                ((phys_blk * (block_size as usize) + slot) * nkv + h) * (row_stride_u32 as usize);

            if !kv_q8 {
                let half_d = hd / 2usize;
                let mut w_idx = tid;
                while w_idx < half_d {
                    let d0 = w_idx * 2usize;
                    k_cache[cache_base + w_idx] = pack_f16_pair(sh_k[d0], sh_k[d0 + 1usize]);
                    v_cache[cache_base + w_idx] = pack_f16_pair(sh_v[d0], sh_v[d0 + 1usize]);
                    w_idx += cdim;
                }
            } else {
                let n_sub = hd / 32usize;
                let mut sub_idx = tid;
                while sub_idx < n_sub {
                    let sub_base = sub_idx * 32usize;
                    let mut k_max = 0.0f32;
                    let mut v_max = 0.0f32;
                    for si in 0..32usize {
                        k_max = f32::max(k_max, f32::abs(sh_k[sub_base + si]));
                        v_max = f32::max(v_max, f32::abs(sh_v[sub_base + si]));
                    }
                    let kd = select(k_max > 0.0f32, k_max / 127.0f32, 0.0f32);
                    let vd = select(v_max > 0.0f32, v_max / 127.0f32, 0.0f32);
                    let ikd = select(kd > 0.0f32, 1.0f32 / kd, 0.0f32);
                    let ivd = select(vd > 0.0f32, 1.0f32 / vd, 0.0f32);

                    let dst_sub = cache_base + sub_idx * 9usize;
                    k_cache[dst_sub] = f32_to_f16_bits(kd);
                    v_cache[dst_sub] = f32_to_f16_bits(vd);

                    for w in 0..8usize {
                        let mut kw = 0u32;
                        let mut vw = 0u32;
                        #[unroll]
                        for bi in 0..4usize {
                            let kq_f = f32::round(sh_k[sub_base + w * 4usize + bi] * ikd);
                            let vq_f = f32::round(sh_v[sub_base + w * 4usize + bi] * ivd);
                            let kq_c = f32::min(f32::max(kq_f, -127.0f32), 127.0f32);
                            let vq_c = f32::min(f32::max(vq_f, -127.0f32), 127.0f32);
                            let k_u8 = u32::cast_from(select(kq_c < 0.0f32, kq_c + 256.0f32, kq_c))
                                & 0xFFu32;
                            let v_u8 = u32::cast_from(select(vq_c < 0.0f32, vq_c + 256.0f32, vq_c))
                                & 0xFFu32;
                            kw = kw | (k_u8 << ((bi * 8usize) as u32));
                            vw = vw | (v_u8 << ((bi * 8usize) as u32));
                        }
                        k_cache[dst_sub + 1usize + w] = kw;
                        v_cache[dst_sub + 1usize + w] = vw;
                    }
                    sub_idx += cdim;
                }
            }
        }
    }
}
