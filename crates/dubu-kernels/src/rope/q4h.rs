#[allow(unused_imports)]
use super::standard::*;

use crate::backend::{GpuBuffer, UmaDevice};
use crate::uma_quant_kernels::pack_ue5m3;

#[allow(unused_imports)]
use super::*;

#[cube]
pub(super) fn shmem_fwht_block32(sh: &mut Shared<[f32]>, dim: usize, tid: usize, cdim: usize) {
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
pub(super) fn write_q4h_from_shmem(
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
pub(super) fn write_kv_q3h_from_shmem(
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
pub(super) fn write_kv_q2h_from_shmem(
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
pub(super) fn write_kv_v_from_shmem(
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
pub(super) fn fused_rope_fwht_kv_q4h_write_kernel(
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
pub(super) fn fused_rope_fwht_kv_q4h_write_ex_kernel(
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
pub(super) fn fused_rope_fwht_kv_q4h_write_packed_qkv_kernel(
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
