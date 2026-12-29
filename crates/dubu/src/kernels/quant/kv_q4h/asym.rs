use super::super::formats_gemv::*;
use super::super::*;
use super::read_kv_q4h_elem;
use crate::kernels::backend::{Device, GpuBuffer};

// 9. Asymmetric Split-K Flash-Decoding: K4V3H & K4V2H (Zero SMEM LUT, Zero QJL)

#[cube]
pub(crate) fn read_kv_q3h_elem(
    cache: &[u32],
    row_base: usize,
    scale_words: usize,
    d: usize,
) -> f32 {
    let b = d / 32usize;
    let g = b / 4usize;
    let s_word = cache[row_base + g / 4usize];
    let s_byte = (s_word >> (((g % 4usize) * 8usize) as u32)) & 0xFFu32;
    let scale = unpack_ue5m3(s_byte);
    let idx = (d % 32usize) as u32;
    let p_base = row_base + scale_words + b * 3usize;
    let c = (((cache[p_base] >> idx) & 1u32) << 2u32)
        | (((cache[p_base + 1usize] >> idx) & 1u32) << 1u32)
        | ((cache[p_base + 2usize] >> idx) & 1u32);
    kv_q3_centroid_reg(c) * scale
}
#[cube]
pub(crate) fn read_kv_q2h_elem(
    cache: &[u32],
    row_base: usize,
    scale_words: usize,
    d: usize,
) -> f32 {
    let b = d / 32usize;
    let g = b / 4usize;
    let s_word = cache[row_base + g / 4usize];
    let s_byte = (s_word >> (((g % 4usize) * 8usize) as u32)) & 0xFFu32;
    let scale = unpack_ue5m3(s_byte);
    let idx = (d % 32usize) as u32;
    let p_base = row_base + scale_words + b * 2usize;
    let c = (((cache[p_base] >> idx) & 1u32) << 1u32) | ((cache[p_base + 1usize] >> idx) & 1u32);
    kv_q2_centroid_reg(c) * scale
}
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn flash_attention_kv_asym_split_kernel(
    q_rot: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    partial_out: &mut [f32],
    partial_ml: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    k_row_stride_u32: u32,
    v_row_stride_u32: u32,
    scale: f32,
    n_splits: u32,
    win_size: u32,
    #[comptime] v_bits: u32,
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
    let kv_len = (pos_start as usize) + b + 1usize;
    let splits_u = n_splits as usize;
    let win_u = win_size as usize;

    let win_start = if win_u > 0usize && kv_len > win_u {
        kv_len - win_u
    } else {
        0usize
    };
    let span = kv_len - win_start;
    let chunk = span.div_ceil(splits_u);
    let sp_start = win_start + sp * chunk;
    let sp_end = usize::min(win_start + (sp + 1usize) * chunk, kv_len);

    let k_scale_words = (hd / 32usize).div_ceil(4usize);
    let v_scale_words = hd.div_ceil(128usize).div_ceil(4usize);

    let q_base = (b * nh + h) * hd;
    let mut sh_q = Shared::<[f32]>::new_slice(512usize);
    let mut sh_acc = Shared::<[f32]>::new_slice(512usize);
    let mut d = tid;
    while d < hd {
        sh_q[d] = q_rot[q_base + d];
        sh_acc[d] = 0.0f32;
        d += pdim;
    }

    let mut m_i = f32::new(-1.0e30);
    let mut l_i = f32::new(0.0);

    for t in sp_start..sp_end {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let slot_head = (phys_blk * (block_size as usize) + slot) * nkv + kv_h;
        let k_row_base = slot_head * (k_row_stride_u32 as usize);
        let v_row_base = slot_head * (v_row_stride_u32 as usize);

        let mut local_dot = 0.0f32;
        let mut dk = tid;
        while dk < hd {
            local_dot += sh_q[dk] * read_kv_q4h_elem(k_cache, k_row_base, k_scale_words, dk);
            dk += pdim;
        }

        let score = plane_sum(local_dot) * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        let mut dv = tid;
        while dv < hd {
            let v_val = if comptime!(v_bits == 2u32) {
                read_kv_q2h_elem(v_cache, v_row_base, v_scale_words, dv)
            } else {
                read_kv_q3h_elem(v_cache, v_row_base, v_scale_words, dv)
            };
            sh_acc[dv] = sh_acc[dv] * alpha + p * v_val;
            dv += pdim;
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    let bh = b * nh + h;
    if tid == 0usize {
        let ml_base = (bh * splits_u + sp) * 2usize;
        partial_ml[ml_base] = m_i;
        partial_ml[ml_base + 1usize] = l_i;
    }
    let p_base = (bh * splits_u + sp) * hd;
    let mut dw = tid;
    while dw < hd {
        partial_out[p_base + dw] = sh_acc[dw];
        dw += pdim;
    }
}
#[cube(launch_unchecked)]
pub(crate) fn flash_attention_kv_asym_reduce_kernel(
    partial_out: &[f32],
    partial_ml: &[f32],
    out: &mut [f32],
    n_heads: u32,
    head_dim: u32,
    n_splits: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let pdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let splits_u = n_splits as usize;
    let bh = b * nh + h;

    let mut m_max = f32::new(-1.0e30);
    for sp in 0..splits_u {
        let ml_base = (bh * splits_u + sp) * 2usize;
        let l_sp = partial_ml[ml_base + 1usize];
        if l_sp > 0.0f32 {
            m_max = f32::max(m_max, partial_ml[ml_base]);
        }
    }

    let mut sum_l = 0.0f32;
    for sp in 0..splits_u {
        let ml_base = (bh * splits_u + sp) * 2usize;
        let m_sp = partial_ml[ml_base];
        let l_sp = partial_ml[ml_base + 1usize];
        if l_sp > 0.0f32 {
            sum_l += f32::exp(m_sp - m_max) * l_sp;
        }
    }

    let o_base = bh * hd;
    let inv_l = 1.0f32 / sum_l;
    let mut d = tid;
    while d < hd {
        let mut acc = 0.0f32;
        for sp in 0..splits_u {
            let ml_base = (bh * splits_u + sp) * 2usize;
            let m_sp = partial_ml[ml_base];
            let l_sp = partial_ml[ml_base + 1usize];
            if l_sp > 0.0f32 {
                let w = f32::exp(m_sp - m_max);
                let p_base = (bh * splits_u + sp) * hd;
                acc += w * partial_out[p_base + d];
            }
        }
        out[o_base + d] = acc * inv_l;
        d += pdim;
    }
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_flash_attention_asym_split(
    dev: &Device,
    q_rot: &GpuBuffer,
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
    block_size: usize,
    k_row_stride_u32: usize,
    v_row_stride_u32: usize,
    scale: f32,
    n_splits: usize,
    window_size: usize,
    v_bits: u32,
) {
    if crate::kernels::metal::try_flash_attention_kv_rot_metal_decode(
        dev,
        q_rot,
        block_table,
        k_cache,
        v_cache,
        Some(partial_out),
        Some(partial_ml),
        out_rot,
        batch,
        pos_start,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        k_row_stride_u32,
        v_row_stride_u32,
        scale,
        n_splits,
        window_size,
        None,
        v_bits,
    ) {
        return;
    }
    let cube_dim = dev.profile.plane_dim.max(32);
    unsafe {
        flash_attention_kv_asym_split_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, n_splits as u32),
            CubeDim::new_1d(cube_dim),
            q_rot.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            partial_out.as_arg(),
            partial_ml.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            k_row_stride_u32 as u32,
            v_row_stride_u32 as u32,
            scale,
            n_splits as u32,
            window_size as u32,
            v_bits,
        );
        flash_attention_kv_asym_reduce_kernel::launch_unchecked(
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
/// Asymmetric Split-K Flash-Decoding (`K = KV_Q4_H`, `V = KV_Q3_H`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_kv_k4v3h_split(
    dev: &Device,
    q_rot: &GpuBuffer,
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
    block_size: usize,
    k_row_stride_u32: usize,
    v_row_stride_u32: usize,
    scale: f32,
    n_splits: usize,
) {
    launch_flash_attention_asym_split(
        dev,
        q_rot,
        block_table,
        k_cache,
        v_cache,
        partial_out,
        partial_ml,
        out_rot,
        batch,
        pos_start,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        k_row_stride_u32,
        v_row_stride_u32,
        scale,
        n_splits,
        0,
        3,
    );
}
/// Asymmetric FlashAttention dispatch (`K = KV_Q4_H`, `V = KV_Q3_H`) for decode (`n_splits`), SWA (`window_size`), and prefill (`batch >= 1`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_kv_k4v3h_ex(
    dev: &Device,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out_rot: &GpuBuffer,
    partial_out: Option<&GpuBuffer>,
    partial_ml: Option<&GpuBuffer>,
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
) {
    launch_flash_attention_asym_ex(
        dev,
        q_rot,
        block_table,
        k_cache,
        v_cache,
        out_rot,
        partial_out,
        partial_ml,
        batch,
        pos_start,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        k_row_stride_u32,
        v_row_stride_u32,
        scale,
        window_size,
        3,
    );
}
/// Asymmetric FlashAttention dispatch (`K = KV_Q4_H`, `V = KV_Q2_H`) for decode (`n_splits`), SWA (`window_size`), and prefill (`batch >= 1`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_kv_k4v2h_ex(
    dev: &Device,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out_rot: &GpuBuffer,
    partial_out: Option<&GpuBuffer>,
    partial_ml: Option<&GpuBuffer>,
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
) {
    launch_flash_attention_asym_ex(
        dev,
        q_rot,
        block_table,
        k_cache,
        v_cache,
        out_rot,
        partial_out,
        partial_ml,
        batch,
        pos_start,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        k_row_stride_u32,
        v_row_stride_u32,
        scale,
        window_size,
        2,
    );
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_flash_attention_asym_ex(
    dev: &Device,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out_rot: &GpuBuffer,
    partial_out: Option<&GpuBuffer>,
    partial_ml: Option<&GpuBuffer>,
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
    v_bits: u32,
) {
    if crate::kernels::metal::try_flash_attention_kv_rot_metal_prefill(
        dev,
        q_rot,
        block_table,
        k_cache,
        v_cache,
        out_rot,
        batch,
        pos_start,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        k_row_stride_u32,
        v_row_stride_u32,
        scale,
        window_size,
        None,
        v_bits,
    ) {
        return;
    }
    let win_len = if window_size > 0 {
        (pos_start + batch).min(window_size)
    } else {
        pos_start + batch
    };
    let want_splits = if batch == 1 && win_len >= 128 {
        (win_len / 64).clamp(1, 16)
    } else {
        1
    };
    let out_per_split = batch * n_heads * head_dim;
    let ml_per_split = batch * n_heads * 2;
    if let (Some(po), Some(pm)) = (partial_out, partial_ml)
        && out_per_split > 0
        && ml_per_split > 0
    {
        let max_s = (po.len / out_per_split).min(pm.len / ml_per_split);
        if max_s >= 1 {
            let n_splits = want_splits.min(max_s).max(1);
            launch_flash_attention_asym_split(
                dev,
                q_rot,
                block_table,
                k_cache,
                v_cache,
                po,
                pm,
                out_rot,
                batch,
                pos_start,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                k_row_stride_u32,
                v_row_stride_u32,
                scale,
                n_splits,
                window_size,
                v_bits,
            );
            return;
        }
    }
    if crate::kernels::metal::try_flash_attention_kv_rot_metal_decode(
        dev,
        q_rot,
        block_table,
        k_cache,
        v_cache,
        None,
        None,
        out_rot,
        batch,
        pos_start,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        k_row_stride_u32,
        v_row_stride_u32,
        scale,
        1,
        window_size,
        None,
        v_bits,
    ) {
        return;
    }
    let po_tmp = dev.empty_f32(out_per_split.max(1));
    let pm_tmp = dev.empty_f32(ml_per_split.max(1));
    launch_flash_attention_asym_split(
        dev,
        q_rot,
        block_table,
        k_cache,
        v_cache,
        &po_tmp,
        &pm_tmp,
        out_rot,
        batch,
        pos_start,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        k_row_stride_u32,
        v_row_stride_u32,
        scale,
        1,
        window_size,
        v_bits,
    );
}
/// Asymmetric Split-K Flash-Decoding (`K = KV_Q4_H`, `V = KV_Q2_H`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_kv_k4v2h_split(
    dev: &Device,
    q_rot: &GpuBuffer,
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
    block_size: usize,
    k_row_stride_u32: usize,
    v_row_stride_u32: usize,
    scale: f32,
    n_splits: usize,
) {
    launch_flash_attention_asym_split(
        dev,
        q_rot,
        block_table,
        k_cache,
        v_cache,
        partial_out,
        partial_ml,
        out_rot,
        batch,
        pos_start,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        k_row_stride_u32,
        v_row_stride_u32,
        scale,
        n_splits,
        0,
        2,
    );
}
