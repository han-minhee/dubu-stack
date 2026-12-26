use super::*;

/// Zero-copy UMA / stream-local TP2 BF16 RDMA exchange via HIPRTC + `hipHostRegister` +
/// `hipEventQuery` spin.
///
/// Returns `Ok(Some(true))` when the exchange completed on-stream (with `buf` updated in place
/// if `inplace_add`, or peer BF16 copied into `rx_buf` otherwise), `Ok(None)` when ineligible
/// (caller should fall back to `dist_exchange_gpu_bf16_peer_into`), or `Err` on transport failure.
pub fn try_dist_exchange_bf16_hip(
    dev: &Device,
    comm: &Arc<dyn crate::dist::CommBackend>,
    buf: &GpuBuffer,
    tx_buf: &GpuBuffer,
    rx_buf: &GpuBuffer,
    len: usize,
    inplace_add: bool,
) -> Result<Option<bool>, String> {
    if !can_use_hiprtc(dev)
        || comm.world_size() != 2
        || !matches!(comm.wire_dtype(), crate::dist::WireDType::Bf16)
        || len == 0
        || !len.is_multiple_of(2)
    {
        return Ok(None);
    }
    let Some((send_hptr, send_len, recv_hptr, recv_len)) = comm.rdma_mr_ptrs() else {
        return Ok(None);
    };
    let n_bytes = len * 2;
    let n_pairs = len / 2;
    if n_bytes > send_len || n_bytes > recv_len / 2 {
        return Ok(None);
    }
    let Some(rt) = runtime() else {
        return Ok(None);
    };
    let mr_d_addrs =
        get_or_register_rdma_mrs(rt.api, comm, send_hptr, send_len, recv_hptr, recv_len)
            .map(|(s, r)| (s as usize, r as usize));
    let send_h_addr = send_hptr as usize;
    let recv_h_addr = recv_hptr as usize;
    let comm_cl = Arc::clone(comm);

    let (reads, writes) = if inplace_add {
        (vec![], vec![buf.handle.clone(), tx_buf.handle.clone()])
    } else {
        (
            vec![buf.handle.clone()],
            vec![tx_buf.handle.clone(), rx_buf.handle.clone()],
        )
    };

    let res = unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            &reads,
            &writes,
            move |stream, reads, writes, capturing| {
                if capturing {
                    return Err(hiprtc_err(
                        "HIPRTC RDMA exchange cannot run during graph capture",
                    ));
                }
                let stream: HipStream = stream.cast();
                let (buf_ptr, tx_ptr, rx_ptr) = if inplace_add {
                    (
                        writes[0].ptr.cast::<c_void>(),
                        writes[1].ptr.cast::<c_void>(),
                        std::ptr::null_mut(),
                    )
                } else {
                    (
                        reads[0].ptr.cast::<c_void>(),
                        writes[0].ptr.cast::<c_void>(),
                        writes[1].ptr.cast::<c_void>(),
                    )
                };
                if buf_ptr.is_null() || tx_ptr.is_null() || (!inplace_add && rx_ptr.is_null()) {
                    return Err(hiprtc_err(
                        "HIPRTC RDMA exchange received null device pointer",
                    ));
                }
                let np_i32 = n_pairs as c_int;
                let vec4_grid = move |a: usize, b: usize| -> u32 {
                    if n_pairs.is_multiple_of(4) && (a & 15) == 0 && (b & 15) == 0 {
                        (n_pairs / 4).div_ceil(256).max(1) as u32
                    } else {
                        n_pairs.div_ceil(256).max(1) as u32
                    }
                };

                if let Some((send_d_addr, recv_d_addr)) = mr_d_addrs {
                    let send_dptr = send_d_addr as HipDevicePtr;
                    let recv_dptr = recv_d_addr as HipDevicePtr;
                    rt.pack_bf16_and_sync(
                        stream,
                        buf_ptr,
                        send_dptr,
                        n_pairs,
                        vec4_grid(buf_ptr as usize, send_d_addr),
                    )?;

                    let remote_off = comm_cl.exchange_peer_mr_raw(n_bytes).map_err(|e| {
                        ServerError::Generic {
                            reason: format!("rdma exchange failed: {e}"),
                            backtrace: Default::default(),
                        }
                    })?;
                    let peer_dptr = recv_dptr.cast::<u8>().add(remote_off).cast::<c_void>();

                    if inplace_add {
                        let mut p_dst2 = buf_ptr;
                        let mut p_peer = peer_dptr;
                        let mut p_np2 = np_i32;
                        let mut add_params: [*mut c_void; 3] = [
                            (&mut p_dst2 as *mut HipDevicePtr).cast(),
                            (&mut p_peer as *mut HipDevicePtr).cast(),
                            (&mut p_np2 as *mut c_int).cast(),
                        ];
                        rt.launch_on_stream(
                            stream,
                            "add_f32_with_bf16_u32_fast",
                            (vec4_grid(buf_ptr as usize, peer_dptr as usize), 1, 1),
                            (256, 1, 1),
                            &mut add_params,
                        )
                        .map_err(|()| hiprtc_err("add_f32_with_bf16_u32_fast failed"))?;
                    } else {
                        let mut p_src2 = peer_dptr;
                        let mut p_dst2 = rx_ptr;
                        let mut p_np2 = np_i32;
                        let mut cpy_params: [*mut c_void; 3] = [
                            (&mut p_src2 as *mut HipDevicePtr).cast(),
                            (&mut p_dst2 as *mut HipDevicePtr).cast(),
                            (&mut p_np2 as *mut c_int).cast(),
                        ];
                        rt.launch_on_stream(
                            stream,
                            "copy_u32_fast",
                            (vec4_grid(peer_dptr as usize, rx_ptr as usize), 1, 1),
                            (256, 1, 1),
                            &mut cpy_params,
                        )
                        .map_err(|()| hiprtc_err("copy_u32_fast failed"))?;
                    }
                    Ok(())
                } else {
                    // Fallback: stream-local async copies without null-stream stalls.
                    let mut p_src = buf_ptr;
                    let mut p_dst = tx_ptr;
                    let mut p_np = np_i32;
                    let mut pack_params: [*mut c_void; 3] = [
                        (&mut p_src as *mut HipDevicePtr).cast(),
                        (&mut p_dst as *mut HipDevicePtr).cast(),
                        (&mut p_np as *mut c_int).cast(),
                    ];
                    rt.launch_on_stream(
                        stream,
                        "pack_f32_to_bf16_u32_fast",
                        (vec4_grid(buf_ptr as usize, tx_ptr as usize), 1, 1),
                        (256, 1, 1),
                        &mut pack_params,
                    )
                    .map_err(|()| hiprtc_err("pack_f32_to_bf16_u32_fast failed"))?;
                    let rc1 = (rt.api.hip_memcpy_async)(
                        send_h_addr as *mut c_void,
                        tx_ptr,
                        n_bytes,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    );
                    if rc1 != HIP_SUCCESS {
                        return Err(hiprtc_err("hipMemcpyAsync D2H before RDMA failed"));
                    }
                    rt.sync_stream_fast(stream)
                        .map_err(|()| hiprtc_err("HIP stream sync before RDMA failed"))?;
                    let remote_off = comm_cl.exchange_peer_mr_raw(n_bytes).map_err(|e| {
                        ServerError::Generic {
                            reason: format!("rdma exchange failed: {e}"),
                            backtrace: Default::default(),
                        }
                    })?;
                    let dst_rx = if inplace_add { tx_ptr } else { rx_ptr };
                    let rc2 = (rt.api.hip_memcpy_async)(
                        dst_rx,
                        (recv_h_addr + remote_off) as *const c_void,
                        n_bytes,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    );
                    if rc2 != HIP_SUCCESS {
                        return Err(hiprtc_err("hipMemcpyAsync H2D after RDMA failed"));
                    }
                    if inplace_add {
                        let mut p_dst2 = buf_ptr;
                        let mut p_peer = dst_rx;
                        let mut p_np2 = np_i32;
                        let mut add_params: [*mut c_void; 3] = [
                            (&mut p_dst2 as *mut HipDevicePtr).cast(),
                            (&mut p_peer as *mut HipDevicePtr).cast(),
                            (&mut p_np2 as *mut c_int).cast(),
                        ];
                        rt.launch_on_stream(
                            stream,
                            "add_f32_with_bf16_u32_fast",
                            (vec4_grid(buf_ptr as usize, dst_rx as usize), 1, 1),
                            (256, 1, 1),
                            &mut add_params,
                        )
                        .map_err(|()| hiprtc_err("add_f32_with_bf16_u32_fast failed"))?;
                    }
                    Ok(())
                }
            },
        )
    };
    match res {
        Ok(()) => {
            dev.record_launch();
            dev.record_launch();
            dev.hal_progress().mark_all_completed_up_to_submitted();
            Ok(Some(true))
        }
        Err(e) => Err(format!("{e:?}")),
    }
}


#[allow(clippy::too_many_arguments)]
pub fn try_dist_exchange_bf16_dsv41_mhc_post_hip(
    dev: &Device,
    comm: &Arc<dyn crate::dist::CommBackend>,
    block_out: &GpuBuffer,
    residual: &GpuBuffer,
    post_w: &GpuBuffer,
    comb_w: &GpuBuffer,
    out_streams: &GpuBuffer,
    batch: usize,
    hc: usize,
    hidden: usize,
) -> Result<Option<bool>, String> {
    let n_f32 = batch * hidden;
    if !can_use_hiprtc(dev)
        || n_f32 == 0
        || !n_f32.is_multiple_of(2)
        || hc == 0
        || hc > 4
        || comm.world_size() != 2
        || !matches!(comm.wire_dtype(), crate::dist::WireDType::Bf16)
    {
        return Ok(None);
    }
    let Some((send_hptr, send_len, recv_hptr, recv_len)) = comm.rdma_mr_ptrs() else {
        return Ok(None);
    };
    let n_pairs = n_f32 / 2;
    let n_bytes = n_pairs * 4;
    if n_bytes > send_len || n_bytes > recv_len / 2 {
        return Ok(None);
    }
    let Some(rt) = runtime() else { return Ok(None) };
    let Some((send_d_addr, recv_d_addr)) =
        get_or_register_rdma_mrs(rt.api, comm, send_hptr, send_len, recv_hptr, recv_len)
            .map(|(s, r)| (s as usize, r as usize))
    else {
        return Ok(None);
    };
    let vec4_grid = move |a: usize, b: usize| -> u32 {
        if n_pairs.is_multiple_of(4) && (a & 15) == 0 && (b & 15) == 0 {
            (n_pairs / 4).div_ceil(256).max(1) as u32
        } else {
            n_pairs.div_ceil(256).max(1) as u32
        }
    };
    let inputs = [
        block_out.handle.clone(),
        residual.handle.clone(),
        post_w.handle.clone(),
        comb_w.handle.clone(),
    ];
    let outputs = [out_streams.handle.clone()];
    let comm_cl = Arc::clone(comm);
    let res = unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            &inputs,
            &outputs,
            move |stream, reads, writes, capturing| {
                if capturing {
                    return Err(hiprtc_err("fused RDMA mhc_post disallowed during capture"));
                }
                let stream: HipStream = stream.cast();
                let b_ptr: HipDevicePtr = reads[0].ptr.cast();
                let r_ptr: HipDevicePtr = reads[1].ptr.cast();
                let pw_ptr: HipDevicePtr = reads[2].ptr.cast();
                let cw_ptr: HipDevicePtr = reads[3].ptr.cast();
                let o_ptr: HipDevicePtr = writes[0].ptr.cast();
                if b_ptr.is_null()
                    || r_ptr.is_null()
                    || pw_ptr.is_null()
                    || cw_ptr.is_null()
                    || o_ptr.is_null()
                {
                    return Err(hiprtc_err(
                        "fused RDMA mhc_post received null device pointer",
                    ));
                }
                let send_dptr = send_d_addr as HipDevicePtr;
                let recv_dptr = recv_d_addr as HipDevicePtr;
                rt.pack_bf16_and_sync(
                    stream,
                    b_ptr,
                    send_dptr,
                    n_pairs,
                    vec4_grid(b_ptr as usize, send_d_addr),
                )?;

                let remote_off =
                    comm_cl
                        .exchange_peer_mr_raw(n_bytes)
                        .map_err(|e| ServerError::Generic {
                            reason: format!("rdma exchange failed: {e}"),
                            backtrace: Default::default(),
                        })?;
                let peer_dptr = recv_dptr.cast::<u8>().add(remote_off).cast::<c_void>();

                let mut p_bo = b_ptr;
                let mut p_peer = peer_dptr;
                let mut p_res = r_ptr;
                let mut p_pw = pw_ptr;
                let mut p_cw = cw_ptr;
                let mut p_out = o_ptr;
                let mut p_b = batch as c_int;
                let mut p_hc = hc as c_int;
                let mut p_h = hidden as c_int;
                let mut params: [*mut c_void; 9] = [
                    (&mut p_bo as *mut HipDevicePtr).cast(),
                    (&mut p_peer as *mut HipDevicePtr).cast(),
                    (&mut p_res as *mut HipDevicePtr).cast(),
                    (&mut p_pw as *mut HipDevicePtr).cast(),
                    (&mut p_cw as *mut HipDevicePtr).cast(),
                    (&mut p_out as *mut HipDevicePtr).cast(),
                    (&mut p_b as *mut c_int).cast(),
                    (&mut p_hc as *mut c_int).cast(),
                    (&mut p_h as *mut c_int).cast(),
                ];
                let post_grid = n_f32.div_ceil(256).max(1) as u32;
                rt.launch_on_stream(
                    stream,
                    "dsv41_mhc_post_add_peer_bf16_w32",
                    (post_grid, 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("dsv41_mhc_post_add_peer_bf16_w32 failed"))
            },
        )
    };
    match res {
        Ok(()) => {
            dev.record_launch();
            dev.record_launch();
            dev.hal_progress().mark_all_completed_up_to_submitted();
            Ok(Some(true))
        }
        Err(e) => Err(format!("{e:?}")),
    }
}

/// Fused single-pass Engram conditional memory gate (`2x extract + 2x rms_norm + signed_sqrt_dot_gate`).
#[allow(clippy::too_many_arguments)]
pub fn try_dsv41_engram_gate_fused(
    dev: &Device,
    eg_kv: &GpuBuffer,
    eg_gate_w: Option<&GpuBuffer>,
    res_streams: &GpuBuffer,
    batch: usize,
    hc: usize,
    hidden: usize,
    eps: f32,
) -> bool {
    if !can_use_hiprtc_in_graph(dev) || batch == 0 || hc == 0 || hidden == 0 {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let has_w = eg_gate_w.is_some();
    let gw_handle = eg_gate_w.map_or_else(|| eg_kv.handle.clone(), |b| b.handle.clone());
    let inputs = [eg_kv.handle.clone(), gw_handle];
    let outputs = [res_streams.handle.clone()];
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_kv = ins[0];
            let mut p_gw = ins[1];
            let mut p_res = outs[0];
            let mut p_hc = hc as c_int;
            let mut p_h = hidden as c_int;
            let mut p_eps = eps;
            let mut p_hw = has_w as c_int;
            let mut params: [*mut c_void; 7] = [
                (&mut p_kv as *mut HipDevicePtr).cast(),
                (&mut p_gw as *mut HipDevicePtr).cast(),
                (&mut p_res as *mut HipDevicePtr).cast(),
                (&mut p_hc as *mut c_int).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_eps as *mut f32).cast(),
                (&mut p_hw as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "dsv41_engram_gate_fused_w32",
                (batch as u32, hc as u32, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("dsv41_engram_gate_fused_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Fused DeepSeek V4.1 mHC pre collapse + RMSNorm + FWHT-32 + Q8_1 blocksum (`B=1`).
#[allow(clippy::too_many_arguments)]
pub fn try_dsv41_mhc_pre_rms_norm_fwht_q8_1(
    dev: &Device,
    streams: &GpuBuffer,
    pre_w: &GpuBuffer,
    norm_w: &GpuBuffer,
    cur_out: &GpuBuffer,
    normed_out: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    q8_sums: &GpuBuffer,
    hc: usize,
    hidden: usize,
    eps: f32,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || hc == 0
        || hc > 8
        || hidden == 0
        || !hidden.is_multiple_of(32)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        streams.handle.clone(),
        pre_w.handle.clone(),
        norm_w.handle.clone(),
    ];
    let outputs = [
        cur_out.handle.clone(),
        normed_out.handle.clone(),
        q8_qs.handle.clone(),
        q8_scales.handle.clone(),
        q8_sums.handle.clone(),
    ];
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_st = ins[0];
            let mut p_pw = ins[1];
            let mut p_nw = ins[2];
            let mut p_cur = outs[0];
            let mut p_nrm = outs[1];
            let mut p_qq = outs[2];
            let mut p_qs = outs[3];
            let mut p_qm = outs[4];
            let mut p_hc = hc as c_int;
            let mut p_h = hidden as c_int;
            let mut p_eps = eps;
            let mut params: [*mut c_void; 11] = [
                (&mut p_st as *mut HipDevicePtr).cast(),
                (&mut p_pw as *mut HipDevicePtr).cast(),
                (&mut p_nw as *mut HipDevicePtr).cast(),
                (&mut p_cur as *mut HipDevicePtr).cast(),
                (&mut p_nrm as *mut HipDevicePtr).cast(),
                (&mut p_qq as *mut HipDevicePtr).cast(),
                (&mut p_qs as *mut HipDevicePtr).cast(),
                (&mut p_qm as *mut HipDevicePtr).cast(),
                (&mut p_hc as *mut c_int).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_eps as *mut f32).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "dsv41_mhc_pre_rms_norm_fwht_q8_1_w32",
                (1, 1, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("dsv41_mhc_pre_rms_norm_fwht_q8_1_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Fused TP2 BF16 RDMA exchange + NemoChonk `wide_res_write_inplace` reading zero-copy `recv_dptr`.
#[allow(clippy::too_many_arguments)]
pub fn try_dist_exchange_bf16_nemochonk_wide_res_write_hip(
    dev: &Device,
    comm: &Arc<dyn crate::dist::CommBackend>,
    streams: &GpuBuffer,
    mix: &GpuBuffer,
    write_w: &GpuBuffer,
    update: &GpuBuffer,
    batch: usize,
    hidden: usize,
    hc: usize,
) -> Result<Option<bool>, String> {
    let n_f32 = batch * hidden;
    if !can_use_hiprtc(dev)
        || n_f32 == 0
        || !n_f32.is_multiple_of(2)
        || hc == 0
        || hc > 8
        || comm.world_size() != 2
        || !matches!(comm.wire_dtype(), crate::dist::WireDType::Bf16)
    {
        return Ok(None);
    }
    let Some((send_hptr, send_len, recv_hptr, recv_len)) = comm.rdma_mr_ptrs() else {
        return Ok(None);
    };
    let n_pairs = n_f32 / 2;
    let n_bytes = n_pairs * 4;
    if n_bytes > send_len || n_bytes > recv_len / 2 {
        return Ok(None);
    }
    let Some(rt) = runtime() else { return Ok(None) };
    let Some((send_d_addr, recv_d_addr)) =
        get_or_register_rdma_mrs(rt.api, comm, send_hptr, send_len, recv_hptr, recv_len)
            .map(|(s, r)| (s as usize, r as usize))
    else {
        return Ok(None);
    };
    let vec4_grid = move |a: usize, b: usize| -> u32 {
        if n_pairs.is_multiple_of(4) && (a & 15) == 0 && (b & 15) == 0 {
            (n_pairs / 4).div_ceil(256).max(1) as u32
        } else {
            n_pairs.div_ceil(256).max(1) as u32
        }
    };
    let inputs = [
        mix.handle.clone(),
        write_w.handle.clone(),
        update.handle.clone(),
    ];
    let outputs = [streams.handle.clone()];
    let comm_cl = Arc::clone(comm);
    let res = unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            &inputs,
            &outputs,
            move |stream, reads, writes, capturing| {
                if capturing {
                    return Err(hiprtc_err(
                        "fused RDMA wide_res_write disallowed during capture",
                    ));
                }
                let stream: HipStream = stream.cast();
                let m_ptr: HipDevicePtr = reads[0].ptr.cast();
                let w_ptr: HipDevicePtr = reads[1].ptr.cast();
                let u_ptr: HipDevicePtr = reads[2].ptr.cast();
                let s_ptr: HipDevicePtr = writes[0].ptr.cast();
                if m_ptr.is_null() || w_ptr.is_null() || u_ptr.is_null() || s_ptr.is_null() {
                    return Err(hiprtc_err("fused RDMA wide_res_write received null ptr"));
                }
                let send_dptr = send_d_addr as HipDevicePtr;
                let recv_dptr = recv_d_addr as HipDevicePtr;
                rt.pack_bf16_and_sync(
                    stream,
                    u_ptr,
                    send_dptr,
                    n_pairs,
                    vec4_grid(u_ptr as usize, send_d_addr),
                )?;

                let remote_off =
                    comm_cl
                        .exchange_peer_mr_raw(n_bytes)
                        .map_err(|e| ServerError::Generic {
                            reason: format!("rdma exchange failed: {e}"),
                            backtrace: Default::default(),
                        })?;
                let peer_dptr = recv_dptr.cast::<u8>().add(remote_off).cast::<c_void>();

                let mut p_st = s_ptr;
                let mut p_mx = m_ptr;
                let mut p_ww = w_ptr;
                let mut p_up = u_ptr;
                let mut p_pr = peer_dptr;
                let mut p_b = batch as c_int;
                let mut p_h = hidden as c_int;
                let mut p_hc = hc as c_int;
                let mut params: [*mut c_void; 8] = [
                    (&mut p_st as *mut HipDevicePtr).cast(),
                    (&mut p_mx as *mut HipDevicePtr).cast(),
                    (&mut p_ww as *mut HipDevicePtr).cast(),
                    (&mut p_up as *mut HipDevicePtr).cast(),
                    (&mut p_pr as *mut HipDevicePtr).cast(),
                    (&mut p_b as *mut c_int).cast(),
                    (&mut p_h as *mut c_int).cast(),
                    (&mut p_hc as *mut c_int).cast(),
                ];
                let post_grid = n_f32.div_ceil(256).max(1) as u32;
                rt.launch_on_stream(
                    stream,
                    "nemochonk_wide_res_write_add_peer_bf16_w32",
                    (post_grid, 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("nemochonk_wide_res_write_add_peer_bf16_w32 failed"))
            },
        )
    };
    match res {
        Ok(()) => {
            dev.record_launch();
            dev.record_launch();
            dev.hal_progress().mark_all_completed_up_to_submitted();
            Ok(Some(true))
        }
        Err(e) => Err(format!("{e:?}")),
    }
}

