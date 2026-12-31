use super::*;

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn kv_write_tied_only_kernel(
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
pub(in super::super) fn kv_write_only_kernel(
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
pub(in super::super) fn fused_qwen4_qsa_qkv_norm_rope_kv_write_kernel(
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
    #[comptime] has_q_norm: bool,
    #[comptime] has_k_norm: bool,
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
