use super::*;

#[allow(clippy::too_many_arguments)]
pub fn try_bidirectional_flash_attention(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    out: &GpuBuffer,
    m_q: usize,
    m_kv: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> bool {
    if !can_use_hiprtc(dev)
        || m_q < 16
        || m_kv == 0
        || (head_dim != 64 && head_dim != 128)
        || n_kv_heads == 0
        || !n_heads.is_multiple_of(n_kv_heads)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma() {
        return false;
    }
    let (pack_qk_name, pack_vt_name, attn_name) = if head_dim == 64 {
        (
            "pack_qk_wmma_f16_d64",
            "pack_vt_wmma_f16_d64",
            "bidirectional_flash_attn_wmma_d64",
        )
    } else {
        (
            "pack_qk_wmma_f16_d128",
            "pack_vt_wmma_f16_d128",
            "bidirectional_flash_attn_wmma_d128",
        )
    };
    let Some(nq_pad) = m_q.checked_next_multiple_of(16) else {
        return false;
    };
    let Some(nk_pad) = m_kv.checked_next_multiple_of(64) else {
        return false;
    };
    // Padded rows of 64 or 128 half values already give 256-byte alignment.
    let bytes = |heads: usize, rows| heads.checked_mul(rows)?.checked_mul(head_dim * 2);
    let Some(q_bytes) = bytes(n_heads, nq_pad) else {
        return false;
    };
    let Some(kv_bytes) = bytes(n_kv_heads, nk_pad) else {
        return false;
    };
    let Some(total_bytes) = kv_bytes
        .checked_mul(2)
        .and_then(|kv| q_bytes.checked_add(kv))
    else {
        return false;
    };
    let inputs = [q.handle.clone(), k.handle.clone(), v.handle.clone()];
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            total_bytes,
            move |stream, [q_ptr, k_ptr, v_ptr], o_ptr, base_ptr| {
                let qp_ptr = base_ptr;
                let kp_ptr = base_ptr.cast::<u8>().add(q_bytes).cast::<c_void>();
                let vp_ptr = base_ptr
                    .cast::<u8>()
                    .add(q_bytes + kv_bytes)
                    .cast::<c_void>();

                let mut p_src_q = q_ptr;
                let mut p_dst_q = qp_ptr;
                let mut p_mq = m_q as c_int;
                let mut p_nqp = nq_pad as c_int;
                let mut p_nh = n_heads as c_int;
                let mut q_params: [*mut c_void; 5] = [
                    (&mut p_src_q as *mut HipDevicePtr).cast(),
                    (&mut p_dst_q as *mut HipDevicePtr).cast(),
                    (&mut p_mq as *mut c_int).cast(),
                    (&mut p_nqp as *mut c_int).cast(),
                    (&mut p_nh as *mut c_int).cast(),
                ];

                let mut p_src_k = k_ptr;
                let mut p_dst_k = kp_ptr;
                let mut p_mkv = m_kv as c_int;
                let mut p_nkp = nk_pad as c_int;
                let mut p_nkv = n_kv_heads as c_int;
                let mut k_params: [*mut c_void; 5] = [
                    (&mut p_src_k as *mut HipDevicePtr).cast(),
                    (&mut p_dst_k as *mut HipDevicePtr).cast(),
                    (&mut p_mkv as *mut c_int).cast(),
                    (&mut p_nkp as *mut c_int).cast(),
                    (&mut p_nkv as *mut c_int).cast(),
                ];

                let mut p_src_v = v_ptr;
                let mut p_dst_v = vp_ptr;
                let mut v_params: [*mut c_void; 5] = [
                    (&mut p_src_v as *mut HipDevicePtr).cast(),
                    (&mut p_dst_v as *mut HipDevicePtr).cast(),
                    (&mut p_mkv as *mut c_int).cast(),
                    (&mut p_nkp as *mut c_int).cast(),
                    (&mut p_nkv as *mut c_int).cast(),
                ];

                let mut p_qp = qp_ptr;
                let mut p_kp = kp_ptr;
                let mut p_vp = vp_ptr;
                let mut p_o = o_ptr;
                let mut p_sc = scale;
                let mut a_params: [*mut c_void; 11] = [
                    (&mut p_qp as *mut HipDevicePtr).cast(),
                    (&mut p_kp as *mut HipDevicePtr).cast(),
                    (&mut p_vp as *mut HipDevicePtr).cast(),
                    (&mut p_o as *mut HipDevicePtr).cast(),
                    (&mut p_mq as *mut c_int).cast(),
                    (&mut p_mkv as *mut c_int).cast(),
                    (&mut p_nqp as *mut c_int).cast(),
                    (&mut p_nkp as *mut c_int).cast(),
                    (&mut p_nh as *mut c_int).cast(),
                    (&mut p_nkv as *mut c_int).cast(),
                    (&mut p_sc as *mut f32).cast(),
                ];

                rt.launch_on_stream(
                    stream,
                    pack_qk_name,
                    ((nq_pad / 16) as u32, n_heads as u32, 1),
                    (256, 1, 1),
                    &mut q_params,
                )
                .and_then(|()| {
                    rt.launch_on_stream(
                        stream,
                        pack_qk_name,
                        ((nk_pad / 16) as u32, n_kv_heads as u32, 1),
                        (256, 1, 1),
                        &mut k_params,
                    )
                })
                .and_then(|()| {
                    rt.launch_on_stream(
                        stream,
                        pack_vt_name,
                        (
                            ((nk_pad / 16) * (head_dim / 32)) as u32,
                            n_kv_heads as u32,
                            1,
                        ),
                        (64, 1, 1),
                        &mut v_params,
                    )
                })
                .and_then(|()| {
                    rt.launch_on_stream(
                        stream,
                        attn_name,
                        (nq_pad.div_ceil(64) as u32, n_heads as u32, 1),
                        (128, 1, 1),
                        &mut a_params,
                    )
                })
                .map_err(|()| hiprtc_err("hiprtc bidirectional flash attention failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// Zero-LDS Wave32 WMMA causal paged FlashAttention-2 prefill (`head_dim ∈ {64, 128, 256, 512}`).
#[allow(clippy::too_many_arguments)]
pub fn try_causal_flash_attention_prefill(
    dev: &Device,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    sinks: &GpuBuffer,
    out: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    window_size: usize,
    scale: f32,
    has_sinks: bool,
    kv_q8: bool,
) -> bool {
    if !can_use_hiprtc(dev) || batch < 16 || !n_heads.is_multiple_of(n_kv_heads) {
        return false;
    }
    let (pack_q_name, pack_kv_name, attn_name, paged_attn_name, grid_z, paged_block_x) =
        match head_dim {
            64 => (
                "pack_qk_wmma_f16_d64",
                "pack_paged_kv_wmma_f16_d64",
                "causal_flash_attn_wmma_d64",
                "causal_flash_attn_paged_wmma_d64",
                1u32,
                128u32,
            ),
            128 => (
                "pack_qk_wmma_f16_d128",
                "pack_paged_kv_wmma_f16_d128",
                "causal_flash_attn_wmma_d128",
                "causal_flash_attn_paged_wmma_d128",
                1u32,
                128u32,
            ),
            256 => (
                "pack_q_wmma_f16_d256",
                "pack_paged_kv_wmma_f16_d256",
                "causal_flash_attn_wmma_d256",
                "causal_flash_attn_paged_wmma_d256",
                1u32,
                128u32,
            ),
            512 => (
                "pack_q_wmma_f16_d512",
                "pack_paged_kv_wmma_f16_d512",
                "causal_flash_attn_wmma_d512",
                "causal_flash_attn_paged_wmma_d512",
                2u32,
                256u32,
            ),
            _ => return false,
        };
    let t_min = if window_size > 0 && (pos_start + 1) > window_size {
        (pos_start + 1) - window_size
    } else {
        0
    };
    let max_kv = pos_start + batch;
    if max_kv <= t_min {
        return false;
    }
    let nq_pad = batch.next_multiple_of(16);
    let nk_pad = (max_kv - t_min).next_multiple_of(16);
    let Some(q_bytes) = n_heads
        .checked_mul(nq_pad)
        .and_then(|v| v.checked_mul(head_dim))
        .and_then(|v| v.checked_mul(2))
    else {
        return false;
    };
    let kv_bytes_opt = n_kv_heads
        .checked_mul(nk_pad)
        .and_then(|v| v.checked_mul(head_dim))
        .and_then(|v| v.checked_mul(2));
    let total_bytes_opt = kv_bytes_opt.and_then(|kv_bytes| {
        q_bytes
            .checked_add(kv_bytes)
            .and_then(|v| v.checked_add(kv_bytes))
    });
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma() {
        return false;
    }
    let use_paged_lds = (std::env::var_os("DUBU_DEV_PAGED_LDS_FA").is_some()
        || total_bytes_opt.is_none_or(|b| b > 256 * 1024 * 1024))
        && std::env::var_os("DUBU_DEV_NO_PAGED_LDS_FA").is_none()
        && rt.has_fn(paged_attn_name)
        && (kv_q8 || row_stride_u32.is_multiple_of(4));
    if use_paged_lds && q_bytes > 0 && q_bytes <= 256 * 1024 * 1024 {
        let inputs = [
            q.handle.clone(),
            block_table.handle.clone(),
            k_cache.handle.clone(),
            v_cache.handle.clone(),
            sinks.handle.clone(),
        ];
        let ok = unsafe {
            enqueue(
                dev,
                &inputs,
                out,
                q_bytes,
                move |stream, [q_ptr, bt_ptr, k_ptr, v_ptr, s_ptr], o_ptr, qp_ptr| {
                    let mut p_sq = q_ptr;
                    let mut p_dq = qp_ptr;
                    let mut p_mq = batch as c_int;
                    let mut p_nqp = nq_pad as c_int;
                    let mut p_nh = n_heads as c_int;
                    let mut pq_params: [*mut c_void; 5] = [
                        (&mut p_sq as *mut HipDevicePtr).cast(),
                        (&mut p_dq as *mut HipDevicePtr).cast(),
                        (&mut p_mq as *mut c_int).cast(),
                        (&mut p_nqp as *mut c_int).cast(),
                        (&mut p_nh as *mut c_int).cast(),
                    ];

                    let mut p_aqp = qp_ptr;
                    let mut p_bt = bt_ptr;
                    let mut p_kc = k_ptr;
                    let mut p_vc = v_ptr;
                    let mut p_as = s_ptr;
                    let mut p_ao = o_ptr;
                    let mut p_tmin = t_min as c_int;
                    let mut p_mkv = max_kv as c_int;
                    let mut p_nkv = n_kv_heads as c_int;
                    let mut p_bs = block_size as c_int;
                    let mut p_rs = row_stride_u32 as c_int;
                    let mut p_ps = pos_start as c_int;
                    let mut p_win = window_size as c_int;
                    let mut p_hs = has_sinks as c_int;
                    let mut p_q8 = kv_q8 as c_int;
                    let mut p_sc = scale;
                    let mut a_params: [*mut c_void; 19] = [
                        (&mut p_aqp as *mut HipDevicePtr).cast(),
                        (&mut p_bt as *mut HipDevicePtr).cast(),
                        (&mut p_kc as *mut HipDevicePtr).cast(),
                        (&mut p_vc as *mut HipDevicePtr).cast(),
                        (&mut p_as as *mut HipDevicePtr).cast(),
                        (&mut p_ao as *mut HipDevicePtr).cast(),
                        (&mut p_mq as *mut c_int).cast(),
                        (&mut p_tmin as *mut c_int).cast(),
                        (&mut p_mkv as *mut c_int).cast(),
                        (&mut p_nqp as *mut c_int).cast(),
                        (&mut p_nh as *mut c_int).cast(),
                        (&mut p_nkv as *mut c_int).cast(),
                        (&mut p_bs as *mut c_int).cast(),
                        (&mut p_rs as *mut c_int).cast(),
                        (&mut p_ps as *mut c_int).cast(),
                        (&mut p_win as *mut c_int).cast(),
                        (&mut p_hs as *mut c_int).cast(),
                        (&mut p_q8 as *mut c_int).cast(),
                        (&mut p_sc as *mut f32).cast(),
                    ];

                    rt.launch_on_stream(
                        stream,
                        pack_q_name,
                        ((nq_pad / 16) as u32, n_heads as u32, 1),
                        (256, 1, 1),
                        &mut pq_params,
                    )
                    .and_then(|()| {
                        rt.launch_on_stream(
                            stream,
                            paged_attn_name,
                            (nq_pad.div_ceil(64) as u32, n_heads as u32, 1),
                            (paged_block_x, 1, 1),
                            &mut a_params,
                        )
                    })
                    .map_err(|()| hiprtc_err("hiprtc paged LDS causal flash attention failed"))
                },
            )
        };
        if ok {
            dev.record_launch();
            dev.record_launch();
            return true;
        }
    }
    let Some(kv_bytes) = n_kv_heads
        .checked_mul(nk_pad)
        .and_then(|v| v.checked_mul(head_dim))
        .and_then(|v| v.checked_mul(2))
    else {
        return false;
    };
    let Some(total_bytes) = q_bytes
        .checked_add(kv_bytes)
        .and_then(|v| v.checked_add(kv_bytes))
    else {
        return false;
    };
    if total_bytes == 0 || total_bytes > 256 * 1024 * 1024 {
        return false;
    }
    let inputs = [
        q.handle.clone(),
        block_table.handle.clone(),
        k_cache.handle.clone(),
        v_cache.handle.clone(),
        sinks.handle.clone(),
    ];
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            total_bytes,
            move |stream, [q_ptr, bt_ptr, k_ptr, v_ptr, s_ptr], o_ptr, base_ptr| {
                let qp_ptr = base_ptr;
                let kp_ptr = base_ptr.cast::<u8>().add(q_bytes).cast::<c_void>();
                let vp_ptr = base_ptr
                    .cast::<u8>()
                    .add(q_bytes + kv_bytes)
                    .cast::<c_void>();

                let mut p_sq = q_ptr;
                let mut p_dq = qp_ptr;
                let mut p_mq = batch as c_int;
                let mut p_nqp = nq_pad as c_int;
                let mut p_nh = n_heads as c_int;
                let mut pq_params: [*mut c_void; 5] = [
                    (&mut p_sq as *mut HipDevicePtr).cast(),
                    (&mut p_dq as *mut HipDevicePtr).cast(),
                    (&mut p_mq as *mut c_int).cast(),
                    (&mut p_nqp as *mut c_int).cast(),
                    (&mut p_nh as *mut c_int).cast(),
                ];

                let mut p_bt = bt_ptr;
                let mut p_kc = k_ptr;
                let mut p_vc = v_ptr;
                let mut p_kp = kp_ptr;
                let mut p_vp = vp_ptr;
                let mut p_tmin = t_min as c_int;
                let mut p_mkv = max_kv as c_int;
                let mut p_nkp = nk_pad as c_int;
                let mut p_nkv = n_kv_heads as c_int;
                let mut p_bs = block_size as c_int;
                let mut p_rs = row_stride_u32 as c_int;
                let mut p_q8 = kv_q8 as c_int;
                let mut pkv_params: [*mut c_void; 12] = [
                    (&mut p_bt as *mut HipDevicePtr).cast(),
                    (&mut p_kc as *mut HipDevicePtr).cast(),
                    (&mut p_vc as *mut HipDevicePtr).cast(),
                    (&mut p_kp as *mut HipDevicePtr).cast(),
                    (&mut p_vp as *mut HipDevicePtr).cast(),
                    (&mut p_tmin as *mut c_int).cast(),
                    (&mut p_mkv as *mut c_int).cast(),
                    (&mut p_nkp as *mut c_int).cast(),
                    (&mut p_nkv as *mut c_int).cast(),
                    (&mut p_bs as *mut c_int).cast(),
                    (&mut p_rs as *mut c_int).cast(),
                    (&mut p_q8 as *mut c_int).cast(),
                ];

                let mut p_aqp = qp_ptr;
                let mut p_akp = kp_ptr;
                let mut p_avp = vp_ptr;
                let mut p_as = s_ptr;
                let mut p_ao = o_ptr;
                let mut p_ps = pos_start as c_int;
                let mut p_win = window_size as c_int;
                let mut p_hs = has_sinks as c_int;
                let mut p_sc = scale;
                let mut a_params: [*mut c_void; 16] = [
                    (&mut p_aqp as *mut HipDevicePtr).cast(),
                    (&mut p_akp as *mut HipDevicePtr).cast(),
                    (&mut p_avp as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_ao as *mut HipDevicePtr).cast(),
                    (&mut p_mq as *mut c_int).cast(),
                    (&mut p_tmin as *mut c_int).cast(),
                    (&mut p_mkv as *mut c_int).cast(),
                    (&mut p_nqp as *mut c_int).cast(),
                    (&mut p_nkp as *mut c_int).cast(),
                    (&mut p_nh as *mut c_int).cast(),
                    (&mut p_nkv as *mut c_int).cast(),
                    (&mut p_ps as *mut c_int).cast(),
                    (&mut p_win as *mut c_int).cast(),
                    (&mut p_hs as *mut c_int).cast(),
                    (&mut p_sc as *mut f32).cast(),
                ];

                rt.launch_on_stream(
                    stream,
                    pack_q_name,
                    ((nq_pad / 16) as u32, n_heads as u32, 1),
                    (256, 1, 1),
                    &mut pq_params,
                )
                .and_then(|()| {
                    rt.launch_on_stream(
                        stream,
                        pack_kv_name,
                        ((nk_pad / 16) as u32, n_kv_heads as u32, 1),
                        (256, 1, 1),
                        &mut pkv_params,
                    )
                })
                .and_then(|()| {
                    rt.launch_on_stream(
                        stream,
                        attn_name,
                        (nq_pad.div_ceil(64) as u32, n_heads as u32, grid_z),
                        (128, 1, 1),
                        &mut a_params,
                    )
                })
                .map_err(|()| hiprtc_err("hiprtc causal flash attention failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
        dev.record_launch();
    }
    ok
}
