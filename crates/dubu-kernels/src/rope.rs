use cubecl::prelude::*;

use crate::backend::{GpuBuffer, UmaDevice};
use crate::fp16_util::{f32_to_f16_bits, pack_f16_pair};
use crate::uma_quant_kernels::pack_ue5m3;

const MAX_HD: usize = 1024;
const MAX_PLANES_PER_CUBE: usize = 32;

fn aligned_rope_cube_dim(dev: &UmaDevice, head_dim: usize) -> u32 {
    let p = dev.profile.plane_dim.max(1);
    let desired = (head_dim as u32).min(256).max(p);
    let aligned = desired.div_ceil(p) * p;
    aligned.min(256).max(p)
}

/// Configuration for frontier RoPE variants: partial RoPE, offset RoPE,
/// inverse RoPE (`derope`), proportional RoPE (`custom_freqs`), weightless V-RMSNorm,
/// tied `K == V`, and KV-shared layer skip (`write_kv = false`).
#[derive(Clone, Copy)]
pub struct RopeConfig<'a> {
    pub rot_dim: usize,
    pub rope_offset: usize,
    pub theta: f32,
    pub neox: bool,
    pub inverse: bool,
    pub custom_freqs: Option<&'a GpuBuffer>,
    pub v_rms_norm: bool,
    pub tie_k_v: bool,
    pub write_kv: bool,
}

impl<'a> RopeConfig<'a> {
    pub fn standard(head_dim: usize, theta: f32, neox: bool) -> Self {
        Self {
            rot_dim: head_dim,
            rope_offset: 0,
            theta,
            neox,
            inverse: false,
            custom_freqs: None,
            v_rms_norm: false,
            tie_k_v: false,
            write_kv: true,
        }
    }
}

#[cube]
fn apply_rope_elem(
    d: usize,
    val: f32,
    sh: &Shared<[f32]>,
    pos: u32,
    rot_dim: u32,
    rope_offset: u32,
    theta: f32,
    custom_freqs: &[f32],
    #[comptime] neox: bool,
    #[comptime] inverse: bool,
    #[comptime] has_custom_freqs: bool,
) -> f32 {
    let ro = rope_offset as usize;
    let rdim = rot_dim as usize;
    if d >= ro && d < ro + rdim {
        let rd = d - ro;
        let half_r = rdim / 2usize;
        let pair_idx = if neox {
            select(rd < half_r, rd, rd - half_r)
        } else {
            rd / 2usize
        };
        let base_freq = f32::powf(
            theta,
            -2.0f32 * f32::cast_from(pair_idx as u32) / f32::cast_from(rot_dim),
        );
        let inv_freq = if has_custom_freqs {
            let ff = custom_freqs[pair_idx];
            select(ff > 1.0e20_f32, 0.0f32, base_freq / ff)
        } else {
            base_freq
        };
        let angle = f32::cast_from(pos) * inv_freq;
        let cos_a = f32::cos(angle);
        let raw_sin = f32::sin(angle);
        let sin_a = if inverse { -raw_sin } else { raw_sin };
        let partner_rd = if neox {
            select(rd < half_r, rd + half_r, rd - half_r)
        } else {
            select((rd % 2usize) == 0usize, rd + 1usize, rd - 1usize)
        };
        let is_first = if neox {
            rd < half_r
        } else {
            (rd % 2usize) == 0usize
        };
        let vp = sh[ro + partner_rd];
        select(is_first, val * cos_a - vp * sin_a, vp * sin_a + val * cos_a)
    } else {
        val
    }
}

/// Standalone in-place RoPE (supports partial, offset, inverse `derope`, and custom frequencies).
#[cube(launch_unchecked)]
fn rope_apply_inplace_kernel(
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
fn rms_norm_rope_inplace_kernel(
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
fn fused_rope_kv_write_ex_kernel(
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

/// Fused QK-RMSNorm + V-RMSNorm + RoPE + KV Cache Write reading packed `[batch, (nh+nkv+nkv)*hd]` QKV output.
/// Writes rotated `Q` to `q_out` without modifying read-only `qkv`, enabling merged `wqkv` projection.
#[cube(launch_unchecked)]
fn fused_rope_kv_write_packed_qkv_kernel(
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
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
    dev: &UmaDevice,
    buf: &GpuBuffer,
    norm_w: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    head_dim: usize,
    rms_eps: f32,
    cfg: RopeConfig<'_>,
) {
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
    dev: &UmaDevice,
    buf: &GpuBuffer,
    norm_w: &GpuBuffer,
    positions: &GpuBuffer,
    batch: usize,
    n_heads: usize,
    head_dim: usize,
    rms_eps: f32,
    cfg: RopeConfig<'_>,
) {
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
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
    let cube_dim = aligned_rope_cube_dim(dev, head_dim);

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
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn fused_rope_kv_write_ex_batched(
    dev: &UmaDevice,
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
    let cube_dim = aligned_rope_cube_dim(dev, head_dim);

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
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn fused_rope_kv_write(
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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
fn kv_write_tied_only_kernel(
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
fn kv_write_only_kernel(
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
fn fused_qwen4_qsa_qkv_norm_rope_kv_write_kernel(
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

#[cube]
fn shmem_fwht_block32(sh: &mut Shared<[f32]>, dim: usize, tid: usize, cdim: usize) {
    let n_blk = dim / 32usize;
    let total_pairs = n_blk * 16usize;
    let mut h = 1usize;
    while h < 32usize {
        let mut p = tid;
        while p < total_pairs {
            let blk = p / 16usize;
            let in_p = p % 16usize;
            let grp = in_p / h;
            let off = in_p % h;
            let j0 = blk * 32usize + grp * (h * 2usize) + off;
            let j1 = j0 + h;
            let a = sh[j0];
            let b = sh[j1];
            sh[j0] = a + b;
            sh[j1] = a - b;
            p += cdim;
        }
        sync_cube();
        h *= 2usize;
    }
    let mut i = tid;
    while i < dim {
        sh[i] = sh[i] * 0.176_776_7_f32;
        i += cdim;
    }
    sync_cube();
}

#[cube]
fn write_q4h_from_shmem(
    sh: &Shared<[f32]>,
    dst: &mut [u32],
    dst_base: usize,
    dim: usize,
    tid: usize,
    cdim: usize,
) {
    let n_sub = dim / 32usize;
    let scale_words = n_sub.div_ceil(4usize);
    let mut sh_scales = Shared::<[u32]>::new_slice(8usize);
    let mut sw = tid;
    while sw < scale_words {
        let mut word = 0u32;
        for b in 0..4usize {
            let sub_i = sw * 4usize + b;
            if sub_i < n_sub {
                let sb = sub_i * 32usize;
                let mut amax = 0.0f32;
                for i in 0..32usize {
                    amax = f32::max(amax, f32::abs(sh[sb + i]));
                }
                let code = pack_ue5m3(amax / 7.5f32);
                word |= (code & 0xFFu32) << ((b * 8usize) as u32);
            }
        }
        sh_scales[sw] = word;
        dst[dst_base + sw] = word;
        sw += cdim;
    }
    sync_cube();

    let total_words = n_sub * 4usize;
    let mut w_idx = tid;
    while w_idx < total_words {
        let sub_i = w_idx / 4usize;
        let in_w = w_idx % 4usize;
        let sb = sub_i * 32usize;
        let sw_val = sh_scales[sub_i / 4usize];
        let s_byte = (sw_val >> (((sub_i % 4usize) * 8usize) as u32)) & 0xFFu32;
        let sc = crate::uma_quant_kernels::unpack_ue5m3(s_byte);
        let inv_s = select(sc > 0.0f32, 1.0f32 / sc, 0.0f32);

        let mut packed = 0u32;
        #[unroll]
        for bi in 0..4usize {
            let byte_i = in_w * 4usize + bi;
            let lo_f = f32::clamp(
                f32::round(sh[sb + byte_i] * inv_s + 8.0f32),
                0.0f32,
                15.0f32,
            );
            let hi_f = f32::clamp(
                f32::round(sh[sb + 16usize + byte_i] * inv_s + 8.0f32),
                0.0f32,
                15.0f32,
            );
            let byte =
                (u32::cast_from(lo_f) & 0x0Fu32) | ((u32::cast_from(hi_f) & 0x0Fu32) << 4u32);
            packed |= byte << ((bi * 8usize) as u32);
        }
        dst[dst_base + scale_words + w_idx] = packed;
        w_idx += cdim;
    }
}

#[cube]
fn write_kv_q3h_from_shmem(
    sh: &Shared<[f32]>,
    dst: &mut [u32],
    dst_base: usize,
    dim: usize,
    tid: usize,
    cdim: usize,
) {
    let n_sub = dim / 32usize;
    let n_grp = dim.div_ceil(128usize);
    let scale_words = n_grp.div_ceil(4usize);
    let mut sh_scales = Shared::<[u32]>::new_slice(8usize);
    let mut sw = tid;
    while sw < scale_words {
        let mut word = 0u32;
        for b in 0..4usize {
            let grp = sw * 4usize + b;
            if grp < n_grp {
                let start = grp * 128usize;
                let end = usize::min(start + 128usize, dim);
                let mut ss = 0.0f32;
                let mut amax = 0.0f32;
                for i in start..end {
                    let v = sh[i];
                    ss += v * v;
                    amax = f32::max(amax, f32::abs(v));
                }
                let rms = f32::sqrt(ss / f32::cast_from(end - start));
                let s = f32::max(rms, amax / 2.65f32);
                let code = pack_ue5m3(s);
                word |= (code & 0xFFu32) << ((b * 8usize) as u32);
            }
        }
        sh_scales[sw] = word;
        dst[dst_base + sw] = word;
        sw += cdim;
    }
    sync_cube();

    let mut b_idx = tid;
    while b_idx < n_sub {
        let grp = b_idx / 4usize;
        let sw_val = sh_scales[grp / 4usize];
        let s_byte = (sw_val >> (((grp % 4usize) * 8usize) as u32)) & 0xFFu32;
        let sc = crate::uma_quant_kernels::unpack_ue5m3(s_byte);
        let inv_s = select(sc > 0.0f32, 1.0f32 / sc, 0.0f32);
        let sb = b_idx * 32usize;
        let mut bp2 = 0u32;
        let mut bp1 = 0u32;
        let mut bp0 = 0u32;
        for i in 0..32usize {
            let v = sh[sb + i] * inv_s;
            let av = f32::abs(v);
            let mag = select(
                av < 0.50055f32,
                0u32,
                select(av < 1.0500f32, 1u32, select(av < 1.74795f32, 2u32, 3u32)),
            );
            let code = select(v >= 0.0f32, 4u32 + mag, 3u32 - mag);
            let sh_i = i as u32;
            bp2 |= ((code >> 2u32) & 1u32) << sh_i;
            bp1 |= ((code >> 1u32) & 1u32) << sh_i;
            bp0 |= (code & 1u32) << sh_i;
        }
        let p_base = dst_base + scale_words + b_idx * 3usize;
        dst[p_base] = bp2;
        dst[p_base + 1usize] = bp1;
        dst[p_base + 2usize] = bp0;
        b_idx += cdim;
    }
}

#[cube]
fn write_kv_q2h_from_shmem(
    sh: &Shared<[f32]>,
    dst: &mut [u32],
    dst_base: usize,
    dim: usize,
    tid: usize,
    cdim: usize,
) {
    let n_sub = dim / 32usize;
    let n_grp = dim.div_ceil(128usize);
    let scale_words = n_grp.div_ceil(4usize);
    let mut sh_scales = Shared::<[u32]>::new_slice(8usize);
    let mut sw = tid;
    while sw < scale_words {
        let mut word = 0u32;
        for b in 0..4usize {
            let grp = sw * 4usize + b;
            if grp < n_grp {
                let start = grp * 128usize;
                let end = usize::min(start + 128usize, dim);
                let mut ss = 0.0f32;
                let mut amax = 0.0f32;
                for i in start..end {
                    let v = sh[i];
                    ss += v * v;
                    amax = f32::max(amax, f32::abs(v));
                }
                let rms = f32::sqrt(ss / f32::cast_from(end - start));
                let s = f32::max(rms, amax / 2.65f32);
                let code = pack_ue5m3(s);
                word |= (code & 0xFFu32) << ((b * 8usize) as u32);
            }
        }
        sh_scales[sw] = word;
        dst[dst_base + sw] = word;
        sw += cdim;
    }
    sync_cube();

    let mut b_idx = tid;
    while b_idx < n_sub {
        let grp = b_idx / 4usize;
        let sw_val = sh_scales[grp / 4usize];
        let s_byte = (sw_val >> (((grp % 4usize) * 8usize) as u32)) & 0xFFu32;
        let sc = crate::uma_quant_kernels::unpack_ue5m3(s_byte);
        let inv_s = select(sc > 0.0f32, 1.0f32 / sc, 0.0f32);
        let sb = b_idx * 32usize;
        let mut bp1 = 0u32;
        let mut bp0 = 0u32;
        for i in 0..32usize {
            let v = sh[sb + i] * inv_s;
            let hi = select(f32::abs(v) >= 0.9816f32, 1u32, 0u32);
            let code = select(
                v >= 0.0f32,
                select(hi != 0u32, 3u32, 2u32),
                select(hi != 0u32, 0u32, 1u32),
            );
            let sh_i = i as u32;
            bp1 |= ((code >> 1u32) & 1u32) << sh_i;
            bp0 |= (code & 1u32) << sh_i;
        }
        let p_base = dst_base + scale_words + b_idx * 2usize;
        dst[p_base] = bp1;
        dst[p_base + 1usize] = bp0;
        b_idx += cdim;
    }
}

#[cube]
fn write_kv_v_from_shmem(
    sh: &Shared<[f32]>,
    dst: &mut [u32],
    dst_base: usize,
    dim: usize,
    tid: usize,
    cdim: usize,
    #[comptime] v_bits: u32,
) {
    if comptime!(v_bits == 3u32) {
        write_kv_q3h_from_shmem(sh, dst, dst_base, dim, tid, cdim);
    } else if comptime!(v_bits == 2u32) {
        write_kv_q2h_from_shmem(sh, dst, dst_base, dim, tid, cdim);
    } else {
        write_q4h_from_shmem(sh, dst, dst_base, dim, tid, cdim);
    }
}

/// Fused Q/K RMSNorm + partial NeoX RoPE + block-32 FWHT + `KV_Q4_H` paged cache write.
/// Outputs Hadamard-rotated `Q_rot` directly for `flash_attention_kv_q4h_split` / `sparse_flash_attention_kv_q4h_split`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn fused_rope_fwht_kv_q4h_write_kernel(
    q_in: &[f32],
    k_in: &[f32],
    v_in: &[f32],
    q_norm_w: &[f32],
    k_norm_w: &[f32],
    q_out_rot: &mut [f32],
    block_table: &[u32],
    k_cache: &mut [u32],
    v_cache: &mut [u32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rot_dim: u32,
    block_size: u32,
    k_row_stride_u32: u32,
    v_row_stride_u32: u32,
    rope_theta: f32,
    rms_eps: f32,
    #[comptime] use_qk_norm: bool,
    #[comptime] neox: bool,
    #[comptime] write_v: bool,
    #[comptime] v_bits: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let pos = pos_start + (b as u32);

    let mut sh_q = Shared::<[f32]>::new_slice(MAX_HD);
    let mut sh_k = Shared::<[f32]>::new_slice(MAX_HD);
    let mut sh_v = Shared::<[f32]>::new_slice(MAX_HD);
    let mut sh_red = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);

    let mut i = tid;
    while i < hd {
        sh_q[i] = if h < nh {
            q_in[(b * nh + h) * hd + i]
        } else {
            0.0f32
        };
        sh_k[i] = if h < nkv {
            k_in[(b * nkv + h) * hd + i]
        } else {
            0.0f32
        };
        sh_v[i] = if h < nkv {
            v_in[(b * nkv + h) * hd + i]
        } else {
            0.0f32
        };
        i += cdim;
    }
    sync_cube();

    if use_qk_norm {
        let mut q_ss = 0.0f32;
        let mut k_ss = 0.0f32;
        let mut j = tid;
        while j < hd {
            let qv = sh_q[j];
            let kv = sh_k[j];
            q_ss += qv * qv;
            k_ss += kv * kv;
            j += cdim;
        }
        let n_planes = cdim / (PLANE_DIM as usize);
        let pq = plane_sum(q_ss);
        if UNIT_POS_PLANE == 0u32 {
            sh_red[PLANE_POS as usize] = pq;
        }
        sync_cube();
        let mut tot_q = 0.0f32;
        for p in 0..n_planes {
            tot_q += sh_red[p];
        }
        sync_cube();
        let pk = plane_sum(k_ss);
        if UNIT_POS_PLANE == 0u32 {
            sh_red[PLANE_POS as usize] = pk;
        }
        sync_cube();
        let mut tot_k = 0.0f32;
        for p in 0..n_planes {
            tot_k += sh_red[p];
        }
        let inv_q = 1.0f32 / f32::sqrt(tot_q / f32::cast_from(head_dim) + rms_eps);
        let inv_k = 1.0f32 / f32::sqrt(tot_k / f32::cast_from(head_dim) + rms_eps);
        let mut j2 = tid;
        while j2 < hd {
            sh_q[j2] = sh_q[j2] * inv_q * q_norm_w[j2];
            sh_k[j2] = sh_k[j2] * inv_k * k_norm_w[j2];
            j2 += cdim;
        }
        sync_cube();
    }

    let d1 = tid + cdim;
    let has_hi = d1 < hd;
    let mut qr0 = 0.0f32;
    let mut qr1 = 0.0f32;
    let mut kr0 = 0.0f32;
    let mut kr1 = 0.0f32;
    if tid < hd {
        qr0 = apply_rope_elem(
            tid, sh_q[tid], &sh_q, pos, rot_dim, 0u32, rope_theta, q_norm_w, neox, false, false,
        );
        kr0 = apply_rope_elem(
            tid, sh_k[tid], &sh_k, pos, rot_dim, 0u32, rope_theta, k_norm_w, neox, false, false,
        );
    }
    if has_hi {
        qr1 = apply_rope_elem(
            d1, sh_q[d1], &sh_q, pos, rot_dim, 0u32, rope_theta, q_norm_w, neox, false, false,
        );
        kr1 = apply_rope_elem(
            d1, sh_k[d1], &sh_k, pos, rot_dim, 0u32, rope_theta, k_norm_w, neox, false, false,
        );
    }
    sync_cube();
    if tid < hd {
        sh_q[tid] = qr0;
        sh_k[tid] = kr0;
    }
    if has_hi {
        sh_q[d1] = qr1;
        sh_k[d1] = kr1;
    }
    sync_cube();

    if h < nh {
        shmem_fwht_block32(&mut sh_q, hd, tid, cdim);
        let mut j = tid;
        while j < hd {
            q_out_rot[(b * nh + h) * hd + j] = sh_q[j];
            j += cdim;
        }
    }
    if h < nkv {
        shmem_fwht_block32(&mut sh_k, hd, tid, cdim);
        let blk_idx = (pos / block_size) as usize;
        let slot = (pos % block_size) as usize;
        let phys_blk = block_table[blk_idx] as usize;
        let slot_head = (phys_blk * (block_size as usize) + slot) * nkv + h;
        let k_base = slot_head * (k_row_stride_u32 as usize);
        write_q4h_from_shmem(&sh_k, k_cache, k_base, hd, tid, cdim);
        if write_v {
            shmem_fwht_block32(&mut sh_v, hd, tid, cdim);
            let v_base = slot_head * (v_row_stride_u32 as usize);
            write_kv_v_from_shmem(&sh_v, v_cache, v_base, hd, tid, cdim, v_bits);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn fused_rope_fwht_kv_asym_write(
    dev: &UmaDevice,
    q_in: &GpuBuffer,
    k_in: &GpuBuffer,
    v_in: &GpuBuffer,
    q_norm_w: Option<&GpuBuffer>,
    k_norm_w: Option<&GpuBuffer>,
    q_out_rot: &GpuBuffer,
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
    k_row_stride_u32: usize,
    v_row_stride_u32: usize,
    rope_theta: f32,
    rms_eps: f32,
    neox: bool,
    v_bits: u32,
) {
    let cube_dim = aligned_rope_cube_dim(dev, head_dim);
    let max_h = n_heads.max(n_kv_heads);
    let use_qk_norm = q_norm_w.is_some() && k_norm_w.is_some();
    let qnw = q_norm_w.unwrap_or(q_in);
    let knw = k_norm_w.unwrap_or(k_in);
    unsafe {
        fused_rope_fwht_kv_q4h_write_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, max_h as u32, 1),
            CubeDim::new_1d(cube_dim),
            q_in.as_arg(),
            k_in.as_arg(),
            v_in.as_arg(),
            qnw.as_arg(),
            knw.as_arg(),
            q_out_rot.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            rot_dim as u32,
            block_size as u32,
            k_row_stride_u32 as u32,
            v_row_stride_u32 as u32,
            rope_theta,
            rms_eps,
            use_qk_norm,
            neox,
            true,
            v_bits,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn fused_rope_fwht_kv_q4h_write(
    dev: &UmaDevice,
    q_in: &GpuBuffer,
    k_in: &GpuBuffer,
    v_in: &GpuBuffer,
    q_norm_w: Option<&GpuBuffer>,
    k_norm_w: Option<&GpuBuffer>,
    q_out_rot: &GpuBuffer,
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
) {
    fused_rope_fwht_kv_asym_write(
        dev,
        q_in,
        k_in,
        v_in,
        q_norm_w,
        k_norm_w,
        q_out_rot,
        block_table,
        k_cache,
        v_cache,
        pos_start,
        batch,
        n_heads,
        n_kv_heads,
        head_dim,
        rot_dim,
        block_size,
        row_stride_u32,
        row_stride_u32,
        rope_theta,
        rms_eps,
        neox,
        4,
    );
}

/// Fused MiniMax MSA Indexer Q/K norm + partial RoPE + block-32 FWHT + `IK_Q4_H` paged write.
#[allow(clippy::too_many_arguments)]
pub fn fused_msa_ik_norm_rope_q4h_write(
    dev: &UmaDevice,
    iq_in: &GpuBuffer,
    ik_in: &GpuBuffer,
    iq_norm_w: &GpuBuffer,
    ik_norm_w: &GpuBuffer,
    iq_out_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    ik_cache: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_ik_heads: usize,
    ik_dim: usize,
    rot_dim: usize,
    block_size: usize,
    ik_row_stride_u32: usize,
    rope_theta: f32,
    rms_eps: f32,
    neox: bool,
) {
    let cube_dim = aligned_rope_cube_dim(dev, ik_dim);
    unsafe {
        fused_rope_fwht_kv_q4h_write_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_ik_heads.max(1) as u32, 1),
            CubeDim::new_1d(cube_dim),
            iq_in.as_arg(),
            ik_in.as_arg(),
            ik_in.as_arg(),
            iq_norm_w.as_arg(),
            ik_norm_w.as_arg(),
            iq_out_rot.as_arg(),
            block_table.as_arg(),
            ik_cache.as_arg(),
            ik_cache.as_arg(),
            pos_start as u32,
            n_ik_heads as u32,
            1u32,
            ik_dim as u32,
            rot_dim as u32,
            block_size as u32,
            ik_row_stride_u32 as u32,
            ik_row_stride_u32 as u32,
            rope_theta,
            rms_eps,
            true,
            neox,
            false,
            4u32,
        );
    }
    dev.record_launch();
}

/// Fused MiniMax MSA Indexer partial RoPE + block-32 FWHT + `IK_Q4_H` paged write without Q/K norm.
#[allow(clippy::too_many_arguments)]
pub fn fused_msa_ik_rope_q4h_write(
    dev: &UmaDevice,
    iq_in: &GpuBuffer,
    ik_in: &GpuBuffer,
    iq_out_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    ik_cache: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_ik_heads: usize,
    ik_dim: usize,
    rot_dim: usize,
    block_size: usize,
    ik_row_stride_u32: usize,
    rope_theta: f32,
    rms_eps: f32,
    neox: bool,
) {
    let cube_dim = aligned_rope_cube_dim(dev, ik_dim);
    unsafe {
        fused_rope_fwht_kv_q4h_write_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_ik_heads.max(1) as u32, 1),
            CubeDim::new_1d(cube_dim),
            iq_in.as_arg(),
            ik_in.as_arg(),
            ik_in.as_arg(),
            iq_in.as_arg(),
            ik_in.as_arg(),
            iq_out_rot.as_arg(),
            block_table.as_arg(),
            ik_cache.as_arg(),
            ik_cache.as_arg(),
            pos_start as u32,
            n_ik_heads as u32,
            1u32,
            ik_dim as u32,
            rot_dim as u32,
            block_size as u32,
            ik_row_stride_u32 as u32,
            ik_row_stride_u32 as u32,
            rope_theta,
            rms_eps,
            false,
            neox,
            false,
            4u32,
        );
    }
    dev.record_launch();
}

/// Fused QK-RMSNorm + V-RMSNorm + frontier RoPE + block-32 FWHT + `KV_Q4_H` paged cache write.
/// Updates `q` in-place with Hadamard-rotated `Q_rot` for `flash_attention_kv_q4h_ex`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn fused_rope_fwht_kv_q4h_write_ex_kernel(
    q: &mut [f32],
    k: &[f32],
    v: &[f32],
    q_norm_w: &[f32],
    k_norm_w: &[f32],
    custom_freqs: &[f32],
    block_table: &[u32],
    k_cache: &mut [u32],
    v_cache: &mut [u32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rot_dim: u32,
    rope_offset: u32,
    block_size: u32,
    k_row_stride_u32: u32,
    v_row_stride_u32: u32,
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
    #[comptime] v_bits: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let pos = pos_start + (b as u32);

    let mut sh_q = Shared::<[f32]>::new_slice(MAX_HD);
    let mut sh_k = Shared::<[f32]>::new_slice(MAX_HD);
    let mut sh_v = Shared::<[f32]>::new_slice(MAX_HD);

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

    let d1 = tid + cdim;
    let has_hi = d1 < hd;
    let mut qr0 = 0.0f32;
    let mut qr1 = 0.0f32;
    let mut kr0 = 0.0f32;
    let mut kr1 = 0.0f32;
    if tid < hd {
        qr0 = apply_rope_elem(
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
        kr0 = apply_rope_elem(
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
        qr1 = apply_rope_elem(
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
        kr1 = apply_rope_elem(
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
    if tid < hd {
        sh_q[tid] = qr0;
        sh_k[tid] = kr0;
    }
    if has_hi {
        sh_q[d1] = qr1;
        sh_k[d1] = kr1;
    }
    sync_cube();

    if h < nh {
        shmem_fwht_block32(&mut sh_q, hd, tid, cdim);
        let mut j = tid;
        while j < hd {
            q[(b * nh + h) * hd + j] = sh_q[j];
            j += cdim;
        }
    }
    if write_kv && h < nkv {
        shmem_fwht_block32(&mut sh_k, hd, tid, cdim);
        shmem_fwht_block32(&mut sh_v, hd, tid, cdim);
        let blk_idx = (pos / block_size) as usize;
        let slot = (pos % block_size) as usize;
        let phys_blk = block_table[blk_idx] as usize;
        let slot_head = (phys_blk * (block_size as usize) + slot) * nkv + h;
        let k_base = slot_head * (k_row_stride_u32 as usize);
        let v_base = slot_head * (v_row_stride_u32 as usize);
        write_q4h_from_shmem(&sh_k, k_cache, k_base, hd, tid, cdim);
        write_kv_v_from_shmem(&sh_v, v_cache, v_base, hd, tid, cdim, v_bits);
    }
}

/// Fused QK-RMSNorm + V-RMSNorm + frontier RoPE + block-32 FWHT + `KV_Q4_H` write from packed `qkv`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn fused_rope_fwht_kv_q4h_write_packed_qkv_kernel(
    qkv: &[f32],
    q_out_rot: &mut [f32],
    q_norm_w: &[f32],
    k_norm_w: &[f32],
    custom_freqs: &[f32],
    block_table: &[u32],
    k_cache: &mut [u32],
    v_cache: &mut [u32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rot_dim: u32,
    rope_offset: u32,
    block_size: u32,
    k_row_stride_u32: u32,
    v_row_stride_u32: u32,
    qkv_stride: u32,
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
    #[comptime] v_bits: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let pos = pos_start + (b as u32);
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

    let d1 = tid + cdim;
    let has_hi = d1 < hd;
    let mut qr0 = 0.0f32;
    let mut qr1 = 0.0f32;
    let mut kr0 = 0.0f32;
    let mut kr1 = 0.0f32;
    if tid < hd {
        qr0 = apply_rope_elem(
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
        kr0 = apply_rope_elem(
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
        qr1 = apply_rope_elem(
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
        kr1 = apply_rope_elem(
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
    if tid < hd {
        sh_q[tid] = qr0;
        sh_k[tid] = kr0;
    }
    if has_hi {
        sh_q[d1] = qr1;
        sh_k[d1] = kr1;
    }
    sync_cube();

    if h < nh {
        shmem_fwht_block32(&mut sh_q, hd, tid, cdim);
        let mut j = tid;
        while j < hd {
            q_out_rot[(b * nh + h) * hd + j] = sh_q[j];
            j += cdim;
        }
    }
    if write_kv && h < nkv {
        shmem_fwht_block32(&mut sh_k, hd, tid, cdim);
        shmem_fwht_block32(&mut sh_v, hd, tid, cdim);
        let blk_idx = (pos / block_size) as usize;
        let slot = (pos % block_size) as usize;
        let phys_blk = block_table[blk_idx] as usize;
        let slot_head = (phys_blk * (block_size as usize) + slot) * nkv + h;
        let k_base = slot_head * (k_row_stride_u32 as usize);
        let v_base = slot_head * (v_row_stride_u32 as usize);
        write_q4h_from_shmem(&sh_k, k_cache, k_base, hd, tid, cdim);
        write_kv_v_from_shmem(&sh_v, v_cache, v_base, hd, tid, cdim, v_bits);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn fused_rope_fwht_kv_asym_write_ex(
    dev: &UmaDevice,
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
    k_row_stride_u32: usize,
    v_row_stride_u32: usize,
    rms_eps: f32,
    cfg: RopeConfig<'_>,
    v_bits: u32,
) {
    let has_q_norm = q_norm_w.is_some();
    let has_k_norm = k_norm_w.is_some();
    let qn = q_norm_w.unwrap_or(q);
    let kn = k_norm_w.unwrap_or(q);
    let has_custom = cfg.custom_freqs.is_some();
    let freqs = cfg.custom_freqs.unwrap_or(q);
    let max_heads = n_heads.max(n_kv_heads) as u32;
    let cube_dim = aligned_rope_cube_dim(dev, head_dim);
    unsafe {
        fused_rope_fwht_kv_q4h_write_ex_kernel::launch_unchecked(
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
            k_cache.as_arg(),
            v_cache.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            cfg.rot_dim as u32,
            cfg.rope_offset as u32,
            block_size as u32,
            k_row_stride_u32 as u32,
            v_row_stride_u32 as u32,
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
            v_bits,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn fused_rope_fwht_kv_q4h_write_ex(
    dev: &UmaDevice,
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
    cfg: RopeConfig<'_>,
) {
    fused_rope_fwht_kv_asym_write_ex(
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
        row_stride_u32,
        rms_eps,
        cfg,
        4,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn fused_rope_fwht_kv_asym_write_packed_qkv(
    dev: &UmaDevice,
    qkv: &GpuBuffer,
    q_out_rot: &GpuBuffer,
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
    k_row_stride_u32: usize,
    v_row_stride_u32: usize,
    rms_eps: f32,
    cfg: RopeConfig<'_>,
    v_bits: u32,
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
        fused_rope_fwht_kv_q4h_write_packed_qkv_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, max_heads, 1),
            CubeDim::new_1d(cube_dim),
            qkv.as_arg(),
            q_out_rot.as_arg(),
            qn.as_arg(),
            kn.as_arg(),
            freqs.as_arg(),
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
            k_row_stride_u32 as u32,
            v_row_stride_u32 as u32,
            qkv_stride as u32,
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
            v_bits,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn fused_rope_fwht_kv_q4h_write_packed_qkv(
    dev: &UmaDevice,
    qkv: &GpuBuffer,
    q_out_rot: &GpuBuffer,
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
    cfg: RopeConfig<'_>,
) {
    fused_rope_fwht_kv_asym_write_packed_qkv(
        dev,
        qkv,
        q_out_rot,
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
        row_stride_u32,
        rms_eps,
        cfg,
        4,
    );
}
