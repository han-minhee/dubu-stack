use super::super::*;
use super::{flash_attention_kv_q4h_reduce_kernel, read_kv_q4h_elem};
use crate::backend::{Device, GpuBuffer};

/// Split-K sparse FlashAttention over `KV_Q4_H` using GPU-selected MSA block indices `[batch, n_kv_heads, k_sel]`.
/// Output remains in block-32 Hadamard space (`out_rot`) so `U_PROG24`/`U3_SLICED` `O_proj` consumes it with zero extra FWHT.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(crate) fn sparse_flash_attention_kv_q4h_split_kernel(
    q_rot: &[f32],
    sel_blocks: &[u32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    partial_out: &mut [f32],
    partial_ml: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_block_size: u32,
    msa_block_size: u32,
    k_sel: u32,
    row_stride_u32: u32,
    scale: f32,
    n_splits: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let sp = CUBE_POS_Z as usize;
    let tid = UNIT_POS_X as usize;
    let pdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let pos_q = (pos_start as usize) + b;
    let k_u = k_sel as usize;
    let msa_bs = msa_block_size as usize;
    let kv_bs = kv_block_size as usize;
    let splits_u = n_splits as usize;
    let scale_words = (hd / 32usize).div_ceil(4usize);

    let chunk = k_u.div_ceil(splits_u);
    let sel_start = sp * chunk;
    let sel_end = (sel_start + chunk).min(k_u);

    let q_base = (b * nh + h) * hd;
    let d1 = tid + pdim;
    let d2 = tid + pdim * 2usize;
    let d3 = tid + pdim * 3usize;

    let q0 = if tid < hd {
        q_rot[q_base + tid]
    } else {
        0.0f32
    };
    let q1 = if d1 < hd { q_rot[q_base + d1] } else { 0.0f32 };
    let q2 = if d2 < hd { q_rot[q_base + d2] } else { 0.0f32 };
    let q3 = if d3 < hd { q_rot[q_base + d3] } else { 0.0f32 };

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let sel_base = (b * nkv + kv_h) * k_u;
    for s_idx in sel_start..sel_end {
        let mb = sel_blocks[sel_base + s_idx] as usize;
        if mb != 0xFFFF_FFFFusize {
            let t_start = mb * msa_bs;
            let t_end = (t_start + msa_bs).min(pos_q + 1usize);
            for t in t_start..t_end {
                let blk_idx = t / kv_bs;
                let slot = t % kv_bs;
                let phys_blk = block_table[blk_idx] as usize;
                let row_base = ((phys_blk * kv_bs + slot) * nkv + kv_h) * (row_stride_u32 as usize);

                let mut local_dot = 0.0f32;
                if tid < hd {
                    local_dot += q0 * read_kv_q4h_elem(k_cache, row_base, scale_words, tid);
                }
                if d1 < hd {
                    local_dot += q1 * read_kv_q4h_elem(k_cache, row_base, scale_words, d1);
                }
                if d2 < hd {
                    local_dot += q2 * read_kv_q4h_elem(k_cache, row_base, scale_words, d2);
                }
                if d3 < hd {
                    local_dot += q3 * read_kv_q4h_elem(k_cache, row_base, scale_words, d3);
                }

                let score = plane_sum(local_dot) * scale;
                let m_new = f32::max(m_i, score);
                let alpha = f32::exp(m_i - m_new);
                let p = f32::exp(score - m_new);

                if tid < hd {
                    acc0 = acc0 * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, tid);
                }
                if d1 < hd {
                    acc1 = acc1 * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, d1);
                }
                if d2 < hd {
                    acc2 = acc2 * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, d2);
                }
                if d3 < hd {
                    acc3 = acc3 * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, d3);
                }
                l_i = l_i * alpha + p;
                m_i = m_new;
            }
        }
    }

    let bh = b * nh + h;
    let out_base = (bh * splits_u + sp) * hd;
    if tid < hd {
        partial_out[out_base + tid] = acc0;
    }
    if d1 < hd {
        partial_out[out_base + d1] = acc1;
    }
    if d2 < hd {
        partial_out[out_base + d2] = acc2;
    }
    if d3 < hd {
        partial_out[out_base + d3] = acc3;
    }
    if tid == 0usize {
        let ml_base = (bh * splits_u + sp) * 2usize;
        partial_ml[ml_base] = m_i;
        partial_ml[ml_base + 1usize] = l_i;
    }
}
/// LDS-shared GQA-16 split-K sparse FlashAttention over `KV_Q4_H` (`head_dim == 128`, Wave32, `gqa % 16 == 0`).
/// Four Wave32 planes cooperatively load each 4-token KV tile into 4 KiB LDS and reuse K+V across 16 Q heads
/// (`16x` less KV DRAM traffic than per-head sparse attention). Output stays in block-32 Hadamard space (`out_rot`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(crate) fn sparse_flash_attention_kv_q4h_gqa16_split_kernel(
    q_rot: &[f32],
    sel_blocks: &[u32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    partial_out: &mut [f32],
    partial_ml: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    kv_block_size: u32,
    msa_block_size: u32,
    k_sel: u32,
    row_stride_u32: u32,
    scale: f32,
    n_splits: u32,
) {
    let b = CUBE_POS_X as usize;
    let h_base = (CUBE_POS_Y as usize) * 16usize;
    let sp = CUBE_POS_Z as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h_base / (nh / nkv);
    let pos_q = (pos_start as usize) + b;
    let k_u = k_sel as usize;
    let msa_bs = msa_block_size as usize;
    let kv_bs = kv_block_size as usize;
    let splits_u = n_splits as usize;

    let chunk = k_u.div_ceil(splits_u);
    let sel_start = sp * chunk;
    let sel_end = (sel_start + chunk).min(k_u);

    let qh0 = h_base + p * 4usize;
    let qh1 = qh0 + 1usize;
    let qh2 = qh0 + 2usize;
    let qh3 = qh0 + 3usize;
    let qb0 = (b * nh + qh0) * 128usize + lane;
    let qb1 = (b * nh + qh1) * 128usize + lane;
    let qb2 = (b * nh + qh2) * 128usize + lane;
    let qb3 = (b * nh + qh3) * 128usize + lane;

    let q0_0 = q_rot[qb0];
    let q0_1 = q_rot[qb0 + 32usize];
    let q0_2 = q_rot[qb0 + 64usize];
    let q0_3 = q_rot[qb0 + 96usize];
    let q1_0 = q_rot[qb1];
    let q1_1 = q_rot[qb1 + 32usize];
    let q1_2 = q_rot[qb1 + 64usize];
    let q1_3 = q_rot[qb1 + 96usize];
    let q2_0 = q_rot[qb2];
    let q2_1 = q_rot[qb2 + 32usize];
    let q2_2 = q_rot[qb2 + 64usize];
    let q2_3 = q_rot[qb2 + 96usize];
    let q3_0 = q_rot[qb3];
    let q3_1 = q_rot[qb3 + 32usize];
    let q3_2 = q_rot[qb3 + 64usize];
    let q3_3 = q_rot[qb3 + 96usize];

    let mut m0 = f32::new(-1.0e30_f32);
    let mut l0 = 0.0f32;
    let mut m1 = f32::new(-1.0e30_f32);
    let mut l1 = 0.0f32;
    let mut m2 = f32::new(-1.0e30_f32);
    let mut l2 = 0.0f32;
    let mut m3 = f32::new(-1.0e30_f32);
    let mut l3 = 0.0f32;

    let mut a0_0 = 0.0f32;
    let mut a0_1 = 0.0f32;
    let mut a0_2 = 0.0f32;
    let mut a0_3 = 0.0f32;
    let mut a1_0 = 0.0f32;
    let mut a1_1 = 0.0f32;
    let mut a1_2 = 0.0f32;
    let mut a1_3 = 0.0f32;
    let mut a2_0 = 0.0f32;
    let mut a2_1 = 0.0f32;
    let mut a2_2 = 0.0f32;
    let mut a2_3 = 0.0f32;
    let mut a3_0 = 0.0f32;
    let mut a3_1 = 0.0f32;
    let mut a3_2 = 0.0f32;
    let mut a3_3 = 0.0f32;

    let mut sh_k = Shared::<[f32]>::new_slice(512usize);
    let mut sh_v = Shared::<[f32]>::new_slice(512usize);

    let byte_idx = lane % 16usize;
    let w_off = 1usize + (byte_idx / 4usize);
    let byte_sh = ((byte_idx % 4usize) * 8usize) as u32;
    let is_lo = lane < 16usize;
    let sel_base = (b * nkv + kv_h) * k_u;

    for s_idx in sel_start..sel_end {
        let mb = sel_blocks[sel_base + s_idx] as usize;
        if mb != 0xFFFF_FFFFusize {
            let t_start = mb * msa_bs;
            let t_end = (t_start + msa_bs).min(pos_q + 1usize);
            let mut t_base = t_start;
            while t_base < t_end {
                let t_load = t_base + p;
                if t_load < t_end {
                    let blk_idx = t_load / kv_bs;
                    let slot = t_load % kv_bs;
                    let phys_blk = block_table[blk_idx] as usize;
                    let row_base =
                        ((phys_blk * kv_bs + slot) * nkv + kv_h) * (row_stride_u32 as usize);

                    let ksw = k_cache[row_base];
                    let ks0 = unpack_ue5m3(ksw);
                    let ks1 = unpack_ue5m3(ksw >> 8u32);
                    let ks2 = unpack_ue5m3(ksw >> 16u32);
                    let ks3 = unpack_ue5m3(ksw >> 24u32);

                    let kb0 = (k_cache[row_base + w_off] >> byte_sh) & 0xFFu32;
                    let kb1 = (k_cache[row_base + w_off + 4usize] >> byte_sh) & 0xFFu32;
                    let kb2 = (k_cache[row_base + w_off + 8usize] >> byte_sh) & 0xFFu32;
                    let kb3 = (k_cache[row_base + w_off + 12usize] >> byte_sh) & 0xFFu32;

                    let sh_off = p * 128usize + lane;
                    sh_k[sh_off] =
                        ks0 * (u4_to_f32_magic(select(is_lo, kb0 & 0xFu32, kb0 >> 4u32)) - 8.0f32);
                    sh_k[sh_off + 32usize] =
                        ks1 * (u4_to_f32_magic(select(is_lo, kb1 & 0xFu32, kb1 >> 4u32)) - 8.0f32);
                    sh_k[sh_off + 64usize] =
                        ks2 * (u4_to_f32_magic(select(is_lo, kb2 & 0xFu32, kb2 >> 4u32)) - 8.0f32);
                    sh_k[sh_off + 96usize] =
                        ks3 * (u4_to_f32_magic(select(is_lo, kb3 & 0xFu32, kb3 >> 4u32)) - 8.0f32);

                    let vsw = v_cache[row_base];
                    let vs0 = unpack_ue5m3(vsw);
                    let vs1 = unpack_ue5m3(vsw >> 8u32);
                    let vs2 = unpack_ue5m3(vsw >> 16u32);
                    let vs3 = unpack_ue5m3(vsw >> 24u32);

                    let vb0 = (v_cache[row_base + w_off] >> byte_sh) & 0xFFu32;
                    let vb1 = (v_cache[row_base + w_off + 4usize] >> byte_sh) & 0xFFu32;
                    let vb2 = (v_cache[row_base + w_off + 8usize] >> byte_sh) & 0xFFu32;
                    let vb3 = (v_cache[row_base + w_off + 12usize] >> byte_sh) & 0xFFu32;

                    sh_v[sh_off] =
                        vs0 * (u4_to_f32_magic(select(is_lo, vb0 & 0xFu32, vb0 >> 4u32)) - 8.0f32);
                    sh_v[sh_off + 32usize] =
                        vs1 * (u4_to_f32_magic(select(is_lo, vb1 & 0xFu32, vb1 >> 4u32)) - 8.0f32);
                    sh_v[sh_off + 64usize] =
                        vs2 * (u4_to_f32_magic(select(is_lo, vb2 & 0xFu32, vb2 >> 4u32)) - 8.0f32);
                    sh_v[sh_off + 96usize] =
                        vs3 * (u4_to_f32_magic(select(is_lo, vb3 & 0xFu32, vb3 >> 4u32)) - 8.0f32);
                }
                sync_cube();

                let u_end = (t_end - t_base).min(4usize);
                for u in 0..u_end {
                    let u_off = u * 128usize + lane;
                    let kf0 = sh_k[u_off];
                    let kf1 = sh_k[u_off + 32usize];
                    let kf2 = sh_k[u_off + 64usize];
                    let kf3 = sh_k[u_off + 96usize];

                    let sc0 = plane_sum(fma(q0_0, kf0, fma(q0_1, kf1, fma(q0_2, kf2, q0_3 * kf3))))
                        * scale;
                    let sc1 = plane_sum(fma(q1_0, kf0, fma(q1_1, kf1, fma(q1_2, kf2, q1_3 * kf3))))
                        * scale;
                    let sc2 = plane_sum(fma(q2_0, kf0, fma(q2_1, kf1, fma(q2_2, kf2, q2_3 * kf3))))
                        * scale;
                    let sc3 = plane_sum(fma(q3_0, kf0, fma(q3_1, kf1, fma(q3_2, kf2, q3_3 * kf3))))
                        * scale;

                    let m0n = f32::max(m0, sc0);
                    let al0 = f32::exp(m0 - m0n);
                    let p0 = f32::exp(sc0 - m0n);

                    let m1n = f32::max(m1, sc1);
                    let al1 = f32::exp(m1 - m1n);
                    let p1 = f32::exp(sc1 - m1n);

                    let m2n = f32::max(m2, sc2);
                    let al2 = f32::exp(m2 - m2n);
                    let p2 = f32::exp(sc2 - m2n);

                    let m3n = f32::max(m3, sc3);
                    let al3 = f32::exp(m3 - m3n);
                    let p3 = f32::exp(sc3 - m3n);

                    let vf0 = sh_v[u_off];
                    let vf1 = sh_v[u_off + 32usize];
                    let vf2 = sh_v[u_off + 64usize];
                    let vf3 = sh_v[u_off + 96usize];

                    a0_0 = fma(p0, vf0, a0_0 * al0);
                    a0_1 = fma(p0, vf1, a0_1 * al0);
                    a0_2 = fma(p0, vf2, a0_2 * al0);
                    a0_3 = fma(p0, vf3, a0_3 * al0);
                    l0 = l0 * al0 + p0;
                    m0 = m0n;

                    a1_0 = fma(p1, vf0, a1_0 * al1);
                    a1_1 = fma(p1, vf1, a1_1 * al1);
                    a1_2 = fma(p1, vf2, a1_2 * al1);
                    a1_3 = fma(p1, vf3, a1_3 * al1);
                    l1 = l1 * al1 + p1;
                    m1 = m1n;

                    a2_0 = fma(p2, vf0, a2_0 * al2);
                    a2_1 = fma(p2, vf1, a2_1 * al2);
                    a2_2 = fma(p2, vf2, a2_2 * al2);
                    a2_3 = fma(p2, vf3, a2_3 * al2);
                    l2 = l2 * al2 + p2;
                    m2 = m2n;

                    a3_0 = fma(p3, vf0, a3_0 * al3);
                    a3_1 = fma(p3, vf1, a3_1 * al3);
                    a3_2 = fma(p3, vf2, a3_2 * al3);
                    a3_3 = fma(p3, vf3, a3_3 * al3);
                    l3 = l3 * al3 + p3;
                    m3 = m3n;
                }
                sync_cube();
                t_base += 4usize;
            }
        }
    }

    let ob0 = ((b * nh + qh0) * splits_u + sp) * 128usize + lane;
    partial_out[ob0] = a0_0;
    partial_out[ob0 + 32usize] = a0_1;
    partial_out[ob0 + 64usize] = a0_2;
    partial_out[ob0 + 96usize] = a0_3;

    let ob1 = ((b * nh + qh1) * splits_u + sp) * 128usize + lane;
    partial_out[ob1] = a1_0;
    partial_out[ob1 + 32usize] = a1_1;
    partial_out[ob1 + 64usize] = a1_2;
    partial_out[ob1 + 96usize] = a1_3;

    let ob2 = ((b * nh + qh2) * splits_u + sp) * 128usize + lane;
    partial_out[ob2] = a2_0;
    partial_out[ob2 + 32usize] = a2_1;
    partial_out[ob2 + 64usize] = a2_2;
    partial_out[ob2 + 96usize] = a2_3;

    let ob3 = ((b * nh + qh3) * splits_u + sp) * 128usize + lane;
    partial_out[ob3] = a3_0;
    partial_out[ob3 + 32usize] = a3_1;
    partial_out[ob3 + 64usize] = a3_2;
    partial_out[ob3 + 96usize] = a3_3;

    if lane == 0usize {
        let ml0 = ((b * nh + qh0) * splits_u + sp) * 2usize;
        partial_ml[ml0] = m0;
        partial_ml[ml0 + 1usize] = l0;
        let ml1 = ((b * nh + qh1) * splits_u + sp) * 2usize;
        partial_ml[ml1] = m1;
        partial_ml[ml1 + 1usize] = l1;
        let ml2 = ((b * nh + qh2) * splits_u + sp) * 2usize;
        partial_ml[ml2] = m2;
        partial_ml[ml2 + 1usize] = l2;
        let ml3 = ((b * nh + qh3) * splits_u + sp) * 2usize;
        partial_ml[ml3] = m3;
        partial_ml[ml3 + 1usize] = l3;
    }
}
#[allow(clippy::too_many_arguments)]
pub fn sparse_flash_attention_kv_q4h_split(
    dev: &Device,
    q_rot: &GpuBuffer,
    sel_blocks: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    partial_out: &GpuBuffer,
    partial_ml: &GpuBuffer,
    out_rot: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_block_size: usize,
    msa_block_size: usize,
    k_sel: usize,
    row_stride_u32: usize,
    scale: f32,
    n_splits: usize,
) {
    let cube_dim = dev.profile.plane_dim.max(32);
    if head_dim == 128
        && cube_dim == 32
        && n_heads.is_multiple_of(n_kv_heads)
        && (n_heads / n_kv_heads).is_multiple_of(16)
    {
        unsafe {
            sparse_flash_attention_kv_q4h_gqa16_split_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, (n_heads / 16) as u32, n_splits as u32),
                CubeDim::new_1d(128),
                q_rot.as_arg(),
                sel_blocks.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                partial_out.as_arg(),
                partial_ml.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                kv_block_size as u32,
                msa_block_size as u32,
                k_sel as u32,
                row_stride_u32 as u32,
                scale,
                n_splits as u32,
            );
            flash_attention_kv_q4h_reduce_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, n_heads as u32, 1),
                CubeDim::new_1d(cube_dim),
                partial_out.as_arg(),
                partial_ml.as_arg(),
                out_rot.as_arg(),
                n_heads as u32,
                head_dim as u32,
                n_splits as u32,
            );
        }
        dev.record_launch();
        dev.record_launch();
        return;
    }
    unsafe {
        sparse_flash_attention_kv_q4h_split_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, n_splits as u32),
            CubeDim::new_1d(cube_dim),
            q_rot.as_arg(),
            sel_blocks.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            partial_out.as_arg(),
            partial_ml.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            kv_block_size as u32,
            msa_block_size as u32,
            k_sel as u32,
            row_stride_u32 as u32,
            scale,
            n_splits as u32,
        );
        flash_attention_kv_q4h_reduce_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            partial_out.as_arg(),
            partial_ml.as_arg(),
            out_rot.as_arg(),
            n_heads as u32,
            head_dim as u32,
            n_splits as u32,
        );
    }
    dev.record_launch();
    dev.record_launch();
}
