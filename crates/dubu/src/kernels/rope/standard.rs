use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{f32_to_f16_bits, pack_f16_pair};

use super::*;

/// Standalone in-place RoPE (supports partial, offset, inverse `derope`, and custom frequencies).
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
    #[comptime] has_qk_norm: bool,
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

    if has_qk_norm {
        let mut local_q = 0.0f32;
        let mut local_k = 0.0f32;
        let mut j = tid;
        while j < hd {
            let qv = sh_q[j];
            let kv = sh_k[j];
            local_q += qv * qv;
            local_k += kv * kv;
            j += cdim;
        }
        let plane_q = plane_sum(local_q);
        let plane_k = plane_sum(local_k);
        let mut red_q = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
        let mut red_k = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
        if UNIT_POS_PLANE == 0u32 {
            red_q[PLANE_POS as usize] = plane_q;
            red_k[PLANE_POS as usize] = plane_k;
        }
        sync_cube();

        let n_planes = cdim / (PLANE_DIM as usize);
        let mut ss_q = 0.0f32;
        let mut ss_k = 0.0f32;
        for p in 0..n_planes {
            ss_q += red_q[p];
            ss_k += red_k[p];
        }
        let inv_q = 1.0f32 / f32::sqrt(ss_q / f32::cast_from(head_dim) + rms_eps);
        let inv_k = 1.0f32 / f32::sqrt(ss_k / f32::cast_from(head_dim) + rms_eps);
        let mut j2 = tid;
        while j2 < hd {
            sh_q[j2] = sh_q[j2] * inv_q * q_norm_w[j2];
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
    #[comptime] has_qk_norm: bool,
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

    if has_qk_norm {
        let mut local_q = 0.0f32;
        let mut local_k = 0.0f32;
        let mut j = tid;
        while j < hd {
            let qv = sh_q[j];
            let kv = sh_k[j];
            local_q += qv * qv;
            local_k += kv * kv;
            j += cdim;
        }
        let plane_q = plane_sum(local_q);
        let plane_k = plane_sum(local_k);
        let mut red_q = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
        let mut red_k = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
        if UNIT_POS_PLANE == 0u32 {
            red_q[PLANE_POS as usize] = plane_q;
            red_k[PLANE_POS as usize] = plane_k;
        }
        sync_cube();

        let n_planes = cdim / (PLANE_DIM as usize);
        let mut ss_q = 0.0f32;
        let mut ss_k = 0.0f32;
        for p in 0..n_planes {
            ss_q += red_q[p];
            ss_k += red_k[p];
        }
        let inv_q = 1.0f32 / f32::sqrt(ss_q / f32::cast_from(head_dim) + rms_eps);
        let inv_k = 1.0f32 / f32::sqrt(ss_k / f32::cast_from(head_dim) + rms_eps);
        let mut j2 = tid;
        while j2 < hd {
            sh_q[j2] = sh_q[j2] * inv_q * q_norm_w[j2];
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
    let has_qk_norm = q_norm_w.is_some() && k_norm_w.is_some();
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
            has_qk_norm,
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
    let has_qk_norm = q_norm_w.is_some() && k_norm_w.is_some();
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
            has_qk_norm,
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
    let has_qk_norm = q_norm_w.is_some() && k_norm_w.is_some();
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
            has_qk_norm,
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
    let has_qk_norm = q_norm_w.is_some() && k_norm_w.is_some();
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
            has_qk_norm,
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
    let has_qk_norm = q_norm_w.is_some() && k_norm_w.is_some();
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
            has_qk_norm,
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
    let has_qk_norm = q_norm_w.is_some() && k_norm_w.is_some();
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
            has_qk_norm,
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

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn kv_write_tied_only_kernel(
    k: &[f32],
    block_table: &[u32],
    k_cache: &mut [u32],
    pos_start: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    #[comptime] kv_q8: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nkv = n_kv_heads as usize;
    let pos = pos_start + (b as u32);
    let src_base = (b * nkv + h) * hd;

    let mut sh_k = Shared::<[f32]>::new_slice(MAX_HD);
    let mut i = tid;
    while i < hd {
        sh_k[i] = k[src_base + i];
        i += cdim;
    }
    sync_cube();

    let blk_idx = (pos / block_size) as usize;
    let slot = (pos % block_size) as usize;
    let phys_blk = block_table[blk_idx] as usize;
    let cache_base =
        ((phys_blk * (block_size as usize) + slot) * nkv + h) * (row_stride_u32 as usize);

    if !kv_q8 {
        let half_d = hd / 2usize;
        let mut w_idx = tid;
        while w_idx < half_d {
            let d0 = w_idx * 2usize;
            k_cache[cache_base + w_idx] = pack_f16_pair(sh_k[d0], sh_k[d0 + 1usize]);
            w_idx += cdim;
        }
    } else {
        let n_sub = hd / 32usize;
        let mut sub_idx = tid;
        while sub_idx < n_sub {
            let sub_base = sub_idx * 32usize;
            let mut k_max = 0.0f32;
            for si in 0..32usize {
                k_max = f32::max(k_max, f32::abs(sh_k[sub_base + si]));
            }
            let kd = select(k_max > 0.0f32, k_max / 127.0f32, 0.0f32);
            let ikd = select(kd > 0.0f32, 1.0f32 / kd, 0.0f32);

            let dst_sub = cache_base + sub_idx * 9usize;
            k_cache[dst_sub] = f32_to_f16_bits(kd);

            for w in 0..8usize {
                let mut kw = 0u32;
                #[unroll]
                for bi in 0..4usize {
                    let kq_f = f32::round(sh_k[sub_base + w * 4usize + bi] * ikd);
                    let kq_c = f32::min(f32::max(kq_f, -127.0f32), 127.0f32);
                    let k_u8 =
                        u32::cast_from(select(kq_c < 0.0f32, kq_c + 256.0f32, kq_c)) & 0xFFu32;
                    kw = kw | (k_u8 << ((bi * 8usize) as u32));
                }
                k_cache[dst_sub + 1usize + w] = kw;
            }
            sub_idx += cdim;
        }
    }
}

#[cube(launch_unchecked)]
pub(super) fn kv_write_only_kernel(
    k: &[f32],
    v: &[f32],
    block_table: &[u32],
    k_cache: &mut [u32],
    v_cache: &mut [u32],
    pos_start: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    #[comptime] kv_q8: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nkv = n_kv_heads as usize;
    let pos = pos_start + (b as u32);
    let src_base = (b * nkv + h) * hd;

    let mut sh_k = Shared::<[f32]>::new_slice(MAX_HD);
    let mut sh_v = Shared::<[f32]>::new_slice(MAX_HD);
    let mut i = tid;
    while i < hd {
        sh_k[i] = k[src_base + i];
        sh_v[i] = v[src_base + i];
        i += cdim;
    }
    sync_cube();

    let blk_idx = (pos / block_size) as usize;
    let slot = (pos % block_size) as usize;
    let phys_blk = block_table[blk_idx] as usize;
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
                    let k_u8 =
                        u32::cast_from(select(kq_c < 0.0f32, kq_c + 256.0f32, kq_c)) & 0xFFu32;
                    let v_u8 =
                        u32::cast_from(select(vq_c < 0.0f32, vq_c + 256.0f32, vq_c)) & 0xFFu32;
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

/// Fused Qwen 4 QSA projection split + QK-RMSNorm + NeoX RoPE + Paged KV Write (`Q_and_gate`, `K`, `V`).
/// `q_and_gate` is interleaved `[batch, n_heads, 2 * head_dim]` -> splits into rotated `q_out` and `q_gate_out`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn fused_qwen4_qsa_qkv_norm_rope_kv_write_kernel(
    q_and_gate: &[f32],
    k: &[f32],
    v: &[f32],
    q_out: &mut [f32],
    q_gate_out: &mut [f32],
    q_norm_w: &[f32],
    k_norm_w: &[f32],
    block_table: &[u32],
    positions: &[u32],
    k_cache: &mut [u32],
    v_cache: &mut [u32],
    pos_start: u32,
    bt_stride: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rot_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    rope_theta: f32,
    rms_eps: f32,
    #[comptime] neox: bool,
    #[comptime] has_qk_norm: bool,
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

    let mut sh_q = Shared::<[f32]>::new_slice(MAX_HD);
    let mut sh_k = Shared::<[f32]>::new_slice(MAX_HD);
    let mut sh_v = Shared::<[f32]>::new_slice(MAX_HD);

    let mut i = tid;
    while i < hd {
        if h < nh {
            let qg_base = (b * nh + h) * 2usize * hd;
            sh_q[i] = q_and_gate[qg_base + i];
            q_gate_out[(b * nh + h) * hd + i] = q_and_gate[qg_base + hd + i];
        } else {
            sh_q[i] = 0.0f32;
        }
        if h < nkv {
            let kv_base = (b * nkv + h) * hd;
            sh_k[i] = k[kv_base + i];
            sh_v[i] = v[kv_base + i];
        } else {
            sh_k[i] = 0.0f32;
            sh_v[i] = 0.0f32;
        }
        i += cdim;
    }
    sync_cube();

    if has_qk_norm {
        let mut local_q = 0.0f32;
        let mut local_k = 0.0f32;
        let mut j = tid;
        while j < hd {
            let qv = sh_q[j];
            let kv = sh_k[j];
            local_q += qv * qv;
            local_k += kv * kv;
            j += cdim;
        }
        let plane_q = plane_sum(local_q);
        let plane_k = plane_sum(local_k);
        let mut red_q = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
        let mut red_k = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
        if UNIT_POS_PLANE == 0u32 {
            red_q[PLANE_POS as usize] = plane_q;
            red_k[PLANE_POS as usize] = plane_k;
        }
        sync_cube();

        let n_planes = cdim / (PLANE_DIM as usize);
        let mut ss_q = 0.0f32;
        let mut ss_k = 0.0f32;
        for p in 0..n_planes {
            ss_q += red_q[p];
            ss_k += red_k[p];
        }
        let inv_q = 1.0f32 / f32::sqrt(ss_q / f32::cast_from(head_dim) + rms_eps);
        let inv_k = 1.0f32 / f32::sqrt(ss_k / f32::cast_from(head_dim) + rms_eps);
        let mut j2 = tid;
        while j2 < hd {
            sh_q[j2] = sh_q[j2] * inv_q * q_norm_w[j2];
            sh_k[j2] = sh_k[j2] * inv_k * k_norm_w[j2];
            j2 += cdim;
        }
        sync_cube();
    }

    let mut k_rot0 = 0.0f32;
    let mut k_rot1 = 0.0f32;
    let has_hi = tid + cdim < hd;
    if tid < hd {
        let q_rot = apply_rope_elem(
            tid, sh_q[tid], &sh_q, pos, rot_dim, 0u32, rope_theta, q_norm_w, neox, false, false,
        );
        if h < nh {
            q_out[(b * nh + h) * hd + tid] = q_rot;
        }
        k_rot0 = apply_rope_elem(
            tid, sh_k[tid], &sh_k, pos, rot_dim, 0u32, rope_theta, k_norm_w, neox, false, false,
        );
    }
    if has_hi {
        let d1 = tid + cdim;
        let q_rot1 = apply_rope_elem(
            d1, sh_q[d1], &sh_q, pos, rot_dim, 0u32, rope_theta, q_norm_w, neox, false, false,
        );
        if h < nh {
            q_out[(b * nh + h) * hd + d1] = q_rot1;
        }
        k_rot1 = apply_rope_elem(
            d1, sh_k[d1], &sh_k, pos, rot_dim, 0u32, rope_theta, k_norm_w, neox, false, false,
        );
    }
    sync_cube();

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
                        let k_u8 =
                            u32::cast_from(select(kq_c < 0.0f32, kq_c + 256.0f32, kq_c)) & 0xFFu32;
                        let v_u8 =
                            u32::cast_from(select(vq_c < 0.0f32, vq_c + 256.0f32, vq_c)) & 0xFFu32;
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
