use super::*;

pub(crate) fn choose_split_kv(
    kv_span: usize,
    n_heads: usize,
    head_dim: usize,
    split_buf: Option<&GpuBuffer>,
) -> Option<(&GpuBuffer, u32)> {
    if kv_span < SPLIT_KV_MIN_KV_SPAN {
        return None;
    }
    let sb = split_buf?;
    let desired = if kv_span > 4096 {
        32usize
    } else if kv_span >= 1024 {
        16usize
    } else if kv_span > 256 || n_heads <= 8 {
        8usize
    } else {
        4usize
    };
    let row_elems = n_heads * (head_dim + 2);
    for cand in [32usize, 16, 8, 4] {
        if cand <= desired && sb.len >= cand * row_elems {
            return Some((sb, cand as u32));
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_split_kv_pass1(
    dev: &Device,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    positions: Option<&GpuBuffer>,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    sinks_buf: &GpuBuffer,
    sb: &GpuBuffer,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    cfg: AttnConfig<'_>,
    has_sinks: bool,
    kv_q8: bool,
    words_per_lane: u32,
    split_kv: u32,
) {
    let indirect_pos = positions.is_some();
    let pos_buf = positions.unwrap_or(block_table);
    let kv_q8_dp4a = kv_q8 && dev.supports_native_dp4a;
    // Pack 4 planes into one WG for compact DP4A Q8 queries (Wave16 -> 64, Wave32 -> 128).
    // On 40-CU ROCm HIP (gfx1151), packing shrinks small-head grids (e.g. 4x2=8 WGs at KV=512).
    let pack_splits = kv_q8_dp4a
        && dev.profile.backend_name != "rocm-hip"
        && (dev.has_fixed_plane_dim(16) || dev.has_fixed_plane_dim(32))
        && split_kv.is_multiple_of(4);
    let cube_dim = if pack_splits {
        CubeDim::new_1d(dev.plane_size_min * 4)
    } else {
        CubeDim::new_1d(dev.plane_size_min)
    };
    let grid_y = if pack_splits { split_kv / 4 } else { split_kv };

    if n_heads.is_multiple_of(n_kv_heads)
        && (n_heads / n_kv_heads).is_multiple_of(4)
        && words_per_lane <= 4
    {
        unsafe {
            flash_attention_split_kv_gqa4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static((n_heads / 4) as u32, grid_y, 1),
                cube_dim,
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                pos_buf.as_arg(),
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
                kv_q8_dp4a,
                pack_splits,
                indirect_pos,
                words_per_lane,
                split_kv,
            );
        }
    } else if n_heads.is_multiple_of(n_kv_heads)
        && (n_heads / n_kv_heads).is_multiple_of(2)
        && words_per_lane <= 2
    {
        unsafe {
            flash_attention_split_kv_pair_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static((n_heads / 2) as u32, grid_y, 1),
                cube_dim,
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                pos_buf.as_arg(),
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
                kv_q8_dp4a,
                pack_splits,
                indirect_pos,
                words_per_lane,
                split_kv,
            );
        }
    } else {
        unsafe {
            flash_attention_split_kv_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_heads as u32, grid_y, 1),
                cube_dim,
                q.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sinks_buf.as_arg(),
                pos_buf.as_arg(),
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
                kv_q8_dp4a,
                pack_splits,
                indirect_pos,
                words_per_lane,
                split_kv,
            );
        }
    }
    dev.record_launch();
}

/// Pass 1 of batched Split-KV FlashDecoding (`batch >= 2`) in `log2` domain.
/// `CUBE_POS_X = h`, `CUBE_POS_Y = split_id`, `CUBE_POS_Z = b`.
/// Pairs with [`flash_attention_split_reduce_exp2_kernel`] launched with `(n_heads, batch, 1)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn flash_attention_split_kv_batched_kernel(
    q: &[f32],
    block_table: &[u32],
    seq_lens: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    split_buf: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    bt_stride: u32,
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] words_per_lane: u32,
    #[comptime] split_kv: u32,
    #[comptime] batched_seqs: bool,
) {
    let split_kv_u = comptime!(split_kv as usize);
    let h = CUBE_POS_X as usize;
    let split_id = CUBE_POS_Y as usize;
    let b = CUBE_POS_Z as usize;
    let lane = UNIT_POS_X as usize;
    let pd = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let bh = b * nh + h;
    let kv_len = if comptime!(batched_seqs) {
        seq_lens[b] as usize
    } else {
        (pos_start as usize) + b + 1usize
    };
    let bt_base = if comptime!(batched_seqs) {
        b * (bt_stride as usize)
    } else {
        usize::new(0i64)
    };
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };
    let total_len = select(kv_len > t_start, kv_len - t_start, 0usize);
    let chunk = total_len.div_ceil(split_kv_u);
    let s_start = t_start + split_id * chunk;
    let s_end_raw = s_start + chunk;
    let s_end = select(s_end_raw < kv_len, s_end_raw, kv_len);
    let scale_log2 = scale * LOG2_E;

    let mut m_i = f32::new(-1.0e30);
    let mut l_i = f32::new(0.0);
    if has_sinks && split_id == 0usize {
        m_i = sinks[h] * LOG2_E;
        l_i = f32::new(1.0);
    }

    let d0 = lane * 4usize;
    let d1 = (lane + pd) * 4usize;
    let d2 = (lane + pd * 2usize) * 4usize;
    let d3 = (lane + pd * 3usize) * 4usize;
    let mut acc0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut acc3 = Vector::<f32, Const<4>>::new(0.0f32);

    if s_start < s_end {
        let q_base = bh * hd;
        let qv0 = load_sh_vec4(q, q_base + d0);
        let mut qv1 = Vector::<f32, Const<4>>::new(0.0f32);
        if words_per_lane >= 2u32 {
            qv1 = load_sh_vec4(q, q_base + d1);
        }
        let mut qv2 = Vector::<f32, Const<4>>::new(0.0f32);
        let mut qv3 = Vector::<f32, Const<4>>::new(0.0f32);
        if words_per_lane == 4u32 {
            qv2 = load_sh_vec4(q, q_base + d2);
            qv3 = load_sh_vec4(q, q_base + d3);
        }

        let sub0 = d0 / 32usize;
        let in_sub_w0 = (d0 % 32usize) / 4usize;
        let q8_off0 = sub0 * 9usize;
        let sub1 = d1 / 32usize;
        let in_sub_w1 = (d1 % 32usize) / 4usize;
        let q8_off1 = sub1 * 9usize;
        let sub2 = d2 / 32usize;
        let in_sub_w2 = (d2 % 32usize) / 4usize;
        let q8_off2 = sub2 * 9usize;
        let sub3 = d3 / 32usize;
        let in_sub_w3 = (d3 % 32usize) / 4usize;
        let q8_off3 = sub3 * 9usize;

        let bs = block_size as usize;
        let r_stride = row_stride_u32 as usize;
        let slot_step = nkv * r_stride;
        let first_blk = s_start / bs;
        let last_blk = (s_end - 1usize) / bs;
        let mut blk_idx = first_blk;
        while blk_idx <= last_blk {
            let phys_blk = block_table[bt_base + blk_idx] as usize;
            let slot_lo = select(blk_idx == first_blk, s_start % bs, 0usize);
            let slot_hi = select(blk_idx == last_blk, ((s_end - 1usize) % bs) + 1usize, bs);
            let mut row_base = ((phys_blk * bs + slot_lo) * nkv + kv_h) * r_stride;
            for _slot in slot_lo..slot_hi {
                let mut local_dot = vec4_dot(
                    qv0,
                    read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8),
                );
                if words_per_lane >= 2u32 {
                    local_dot += vec4_dot(
                        qv1,
                        read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8),
                    );
                }
                if words_per_lane == 4u32 {
                    local_dot += vec4_dot(
                        qv2,
                        read_kv_vec4(k_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8),
                    ) + vec4_dot(
                        qv3,
                        read_kv_vec4(k_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8),
                    );
                }
                let score = plane_sum(local_dot) * scale_log2;
                let m_new = f32::max(m_i, score);
                let alpha = f32::exp2(m_i - m_new);
                let p = f32::exp2(score - m_new);
                let va = Vector::new(alpha);
                let vp = Vector::new(p);
                let v0 = read_kv_vec4(v_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
                acc0 = fma(vp, v0, acc0 * va);
                if words_per_lane >= 2u32 {
                    let v1 = read_kv_vec4(v_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
                    acc1 = fma(vp, v1, acc1 * va);
                }
                if words_per_lane == 4u32 {
                    let v2 = read_kv_vec4(v_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8);
                    let v3 = read_kv_vec4(v_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8);
                    acc2 = fma(vp, v2, acc2 * va);
                    acc3 = fma(vp, v3, acc3 * va);
                }
                l_i = l_i * alpha + p;
                m_i = m_new;
                row_base += slot_step;
            }
            blk_idx += 1usize;
        }
    }

    let split_stride = hd + 2usize;
    let slot_base = (bh * split_kv_u + split_id) * split_stride;
    store_sh_vec4(split_buf, slot_base + d0, acc0);
    if words_per_lane >= 2u32 {
        store_sh_vec4(split_buf, slot_base + d1, acc1);
    }
    if words_per_lane == 4u32 {
        store_sh_vec4(split_buf, slot_base + d2, acc2);
        store_sh_vec4(split_buf, slot_base + d3, acc3);
    }
    if lane == 0usize {
        split_buf[slot_base + hd] = m_i;
        split_buf[slot_base + hd + 1usize] = l_i;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_split_kv_batched(
    dev: &Device,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    seq_lens: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    sinks_buf: &GpuBuffer,
    out: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    bt_stride: usize,
    cfg: AttnConfig<'_>,
    has_sinks: bool,
    kv_q8: bool,
    words_per_lane: u32,
    split_kv: u32,
    batched_seqs: bool,
) {
    let sb = dev.empty_f32(batch * n_heads * (split_kv as usize) * (head_dim + 2));
    unsafe {
        flash_attention_split_kv_batched_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_heads as u32, split_kv, batch as u32),
            CubeDim::new_1d(dev.plane_size_min),
            q.as_arg(),
            block_table.as_arg(),
            seq_lens.as_arg(),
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
            bt_stride as u32,
            cfg.window_size as u32,
            cfg.scale,
            has_sinks,
            kv_q8,
            words_per_lane,
            split_kv,
            batched_seqs,
        );
    }
    dev.record_launch();
    unsafe {
        flash_attention_split_reduce_exp2_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_heads as u32, batch as u32, 1),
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
}
