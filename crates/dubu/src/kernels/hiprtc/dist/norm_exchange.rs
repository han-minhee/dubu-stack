use super::*;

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
    #[cfg(feature = "usb4-rdma")]
    let usb4_opt = lookup_usb4_inner(send_hptr, send_len, recv_hptr, recv_len);
    #[cfg(not(feature = "usb4-rdma"))]
    let _usb4_opt: Option<()> = None;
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

                #[cfg(feature = "usb4-rdma")]
                let (remote_off, deferred_refill) = if let Some(ref u) = usb4_opt {
                    (
                        u.exchange_peer_mr_no_refill(n_bytes).map_err(|e| {
                            ServerError::Generic {
                                reason: format!("rdma exchange failed: {e}"),
                                backtrace: Default::default(),
                            }
                        })?,
                        true,
                    )
                } else {
                    (
                        comm_cl.exchange_peer_mr_raw(n_bytes).map_err(|e| {
                            ServerError::Generic {
                                reason: format!("rdma exchange failed: {e}"),
                                backtrace: Default::default(),
                            }
                        })?,
                        false,
                    )
                };
                #[cfg(not(feature = "usb4-rdma"))]
                let (remote_off, deferred_refill) = (
                    comm_cl
                        .exchange_peer_mr_raw(n_bytes)
                        .map_err(|e| ServerError::Generic {
                            reason: format!("rdma exchange failed: {e}"),
                            backtrace: Default::default(),
                        })?,
                    false,
                );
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
                let launch_res = rt
                    .launch_on_stream(
                        stream,
                        "nemochonk_wide_res_write_add_peer_bf16_w32",
                        (post_grid, 1, 1),
                        (256, 1, 1),
                        &mut params,
                    )
                    .map_err(|()| hiprtc_err("nemochonk_wide_res_write_add_peer_bf16_w32 failed"));
                #[cfg(feature = "usb4-rdma")]
                if deferred_refill && let Some(ref u) = usb4_opt {
                    let refill_res = u
                        .finish_imm_recv_refill()
                        .map_err(|e| ServerError::Generic {
                            reason: format!("rdma recv refill failed: {e}"),
                            backtrace: Default::default(),
                        });
                    launch_res?;
                    return refill_res;
                }
                let _ = deferred_refill;
                launch_res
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

/// Fused TP2 BF16 RDMA exchange + RMSNorm epilogue reading zero-copy `recv_dptr` directly.
///
/// Modes:
/// - `0`: `delta = rms_norm(delta + peer_bf16, weight, eps)` (`HY4Flash`)
/// - `1`: `residual += delta + peer_bf16; normed = rms_norm(residual, weight, eps)` (`Standard`)
/// - `2`: `delta += peer_bf16; residual += rms_norm(delta, weight, eps)` (`MuseGlimmer`)
#[allow(clippy::too_many_arguments)]
pub fn try_dist_exchange_bf16_add_rms_norm_hip(
    dev: &Device,
    comm: &Arc<dyn crate::dist::CommBackend>,
    residual: Option<&GpuBuffer>,
    delta: &GpuBuffer,
    weight: &GpuBuffer,
    normed: Option<&GpuBuffer>,
    rows: usize,
    cols: usize,
    eps: f32,
    mode: c_int,
) -> Result<Option<bool>, String> {
    let n_f32 = rows * cols;
    if !can_use_hiprtc(dev)
        || n_f32 == 0
        || !n_f32.is_multiple_of(2)
        || rows == 0
        || cols == 0
        || comm.world_size() != 2
        || !matches!(comm.wire_dtype(), crate::dist::WireDType::Bf16)
    {
        return Ok(None);
    }
    if (mode == 1 && (residual.is_none() || normed.is_none())) || (mode == 2 && residual.is_none())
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
    let Some(rt) = runtime() else {
        return Ok(None);
    };
    if !rt.has_fn("fused_add_comm_bf16_rms_norm_w32") {
        return Ok(None);
    }
    let Some((send_d_addr, recv_d_addr)) =
        get_or_register_rdma_mrs(rt.api, comm, send_hptr, send_len, recv_hptr, recv_len)
            .map(|(s, r)| (s as usize, r as usize))
    else {
        return Ok(None);
    };
    #[cfg(feature = "usb4-rdma")]
    let usb4_opt = lookup_usb4_inner(send_hptr, send_len, recv_hptr, recv_len);
    let comm_cl = Arc::clone(comm);
    let has_res = residual.is_some();
    let has_norm = normed.is_some();
    let reads = [weight.handle.clone()];
    let mut writes = vec![delta.handle.clone()];
    if let Some(r) = residual {
        writes.push(r.handle.clone());
    }
    if let Some(n) = normed {
        writes.push(n.handle.clone());
    }
    let res = unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            &reads,
            &writes,
            move |stream, reads, writes, capturing| {
                if capturing {
                    return Err(hiprtc_err(
                        "fused RDMA add_rms_norm disallowed during capture",
                    ));
                }
                let stream: HipStream = stream.cast();
                let w_ptr: HipDevicePtr = reads[0].ptr.cast();
                let d_ptr: HipDevicePtr = writes[0].ptr.cast();
                let mut wi = 1usize;
                let r_ptr: HipDevicePtr = if has_res {
                    let p = writes[wi].ptr.cast();
                    wi += 1;
                    p
                } else {
                    d_ptr
                };
                let n_ptr: HipDevicePtr = if has_norm {
                    writes[wi].ptr.cast()
                } else {
                    d_ptr
                };
                if w_ptr.is_null() || d_ptr.is_null() || r_ptr.is_null() || n_ptr.is_null() {
                    return Err(hiprtc_err("fused RDMA add_rms_norm received null ptr"));
                }
                let send_dptr = send_d_addr as HipDevicePtr;
                let recv_dptr = recv_d_addr as HipDevicePtr;
                #[cfg(feature = "usb4-rdma")]
                let (peer_arg, deferred_refill) = if rows >= 64
                    && cols.is_multiple_of(32)
                    && let Some(ref u) = usb4_opt
                    && let Some(p) = exec_prefill_quant_or_tiled_add(
                        rt,
                        u,
                        stream,
                        d_ptr,
                        send_d_addr,
                        send_len,
                        recv_d_addr,
                        recv_len,
                        n_f32,
                    )? {
                    (p, false)
                } else {
                    rt.pack_bf16_and_sync(
                        stream,
                        d_ptr,
                        send_dptr,
                        n_pairs,
                        vec4_grid_for(n_pairs, d_ptr as usize, send_d_addr),
                    )?;
                    let (remote_off, dr) = if let Some(ref u) = usb4_opt {
                        (
                            u.exchange_peer_mr_no_refill(n_bytes).map_err(|e| {
                                ServerError::Generic {
                                    reason: format!("rdma exchange failed: {e}"),
                                    backtrace: Default::default(),
                                }
                            })?,
                            true,
                        )
                    } else {
                        (
                            comm_cl.exchange_peer_mr_raw(n_bytes).map_err(|e| {
                                ServerError::Generic {
                                    reason: format!("rdma exchange failed: {e}"),
                                    backtrace: Default::default(),
                                }
                            })?,
                            false,
                        )
                    };
                    (recv_dptr.cast::<u8>().add(remote_off).cast::<c_void>(), dr)
                };
                #[cfg(not(feature = "usb4-rdma"))]
                let peer_arg = {
                    rt.pack_bf16_and_sync(
                        stream,
                        d_ptr,
                        send_dptr,
                        n_pairs,
                        vec4_grid_for(n_pairs, d_ptr as usize, send_d_addr),
                    )?;
                    let remote_off = comm_cl.exchange_peer_mr_raw(n_bytes).map_err(|e| {
                        ServerError::Generic {
                            reason: format!("rdma exchange failed: {e}"),
                            backtrace: Default::default(),
                        }
                    })?;
                    recv_dptr.cast::<u8>().add(remote_off).cast::<c_void>()
                };
                let mut p_res = r_ptr;
                let mut p_del = d_ptr;
                let mut p_pr = peer_arg;
                let mut p_w = w_ptr;
                let mut p_nrm = n_ptr;
                let mut p_cols = cols as c_int;
                let mut p_eps = eps;
                let mut p_mode = mode;
                let mut params: [*mut c_void; 8] = [
                    (&mut p_res as *mut HipDevicePtr).cast(),
                    (&mut p_del as *mut HipDevicePtr).cast(),
                    (&mut p_pr as *mut HipDevicePtr).cast(),
                    (&mut p_w as *mut HipDevicePtr).cast(),
                    (&mut p_nrm as *mut HipDevicePtr).cast(),
                    (&mut p_cols as *mut c_int).cast(),
                    (&mut p_eps as *mut f32).cast(),
                    (&mut p_mode as *mut c_int).cast(),
                ];
                let launch_res = rt
                    .launch_on_stream(
                        stream,
                        "fused_add_comm_bf16_rms_norm_w32",
                        (rows as u32, 1, 1),
                        (256, 1, 1),
                        &mut params,
                    )
                    .map_err(|()| hiprtc_err("fused_add_comm_bf16_rms_norm_w32 failed"));
                #[cfg(feature = "usb4-rdma")]
                if deferred_refill && let Some(ref u) = usb4_opt {
                    let refill_res = u
                        .finish_imm_recv_refill()
                        .map_err(|e| ServerError::Generic {
                            reason: format!("rdma recv refill failed: {e}"),
                            backtrace: Default::default(),
                        });
                    launch_res?;
                    return refill_res;
                }
                launch_res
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

/// Fused TP2 BF16 RDMA exchange + Post-RMSNorm + Residual Add + Scale + Pre-RMSNorm
/// (+ optional FWHT-32 + Q8_1 with or without block sums) reading zero-copy `recv_dptr` directly.
///
/// `q8_mode`:
/// - `0`: write `normed` only
/// - `1`: write `q8_qs` + `q8_scales` only (`Gemma4`)
/// - `2`: write `q8_qs` + `q8_scales` + `q8_sums` only (`MuseGlimmer` / `Standard`)
/// - `3`: write `normed` + `q8_qs` + `q8_scales` + `q8_sums`
#[allow(clippy::too_many_arguments)]
pub fn try_dist_exchange_bf16_post_add_pre_rms_norm_hip(
    dev: &Device,
    comm: &Arc<dyn crate::dist::CommBackend>,
    delta: &GpuBuffer,
    post_w: &GpuBuffer,
    residual: &GpuBuffer,
    pre_w: &GpuBuffer,
    normed: Option<&GpuBuffer>,
    q8_qs: Option<&GpuBuffer>,
    q8_scales: Option<&GpuBuffer>,
    q8_sums: Option<&GpuBuffer>,
    rows: usize,
    cols: usize,
    post_eps: f32,
    pre_eps: f32,
    out_scale: f32,
    do_fwht: bool,
    q8_mode: c_int,
) -> Result<Option<bool>, String> {
    let n_f32 = rows * cols;
    if !can_use_hiprtc(dev)
        || rows == 0
        || cols == 0
        || !cols.is_multiple_of(32)
        || n_f32 == 0
        || !n_f32.is_multiple_of(2)
        || comm.world_size() != 2
        || !matches!(comm.wire_dtype(), crate::dist::WireDType::Bf16)
    {
        return Ok(None);
    }
    match q8_mode {
        0 => {
            if normed.is_none() {
                return Ok(None);
            }
        }
        1 => {
            if q8_qs.is_none() || q8_scales.is_none() {
                return Ok(None);
            }
        }
        2 => {
            if q8_qs.is_none() || q8_scales.is_none() || q8_sums.is_none() {
                return Ok(None);
            }
        }
        3 => {
            if normed.is_none() || q8_qs.is_none() || q8_scales.is_none() || q8_sums.is_none() {
                return Ok(None);
            }
        }
        _ => return Ok(None),
    }
    let Some((send_hptr, send_len, recv_hptr, recv_len)) = comm.rdma_mr_ptrs() else {
        return Ok(None);
    };
    let n_pairs = n_f32 / 2;
    let n_bytes = n_pairs * 4;
    if n_bytes > send_len || n_bytes > recv_len / 2 {
        return Ok(None);
    }
    let Some(rt) = runtime() else {
        return Ok(None);
    };
    if !rt.has_fn("fused_post_add_comm_bf16_scale_pre_rms_norm_w32") {
        return Ok(None);
    }
    let Some((send_d_addr, recv_d_addr)) =
        get_or_register_rdma_mrs(rt.api, comm, send_hptr, send_len, recv_hptr, recv_len)
            .map(|(s, r)| (s as usize, r as usize))
    else {
        return Ok(None);
    };
    #[cfg(feature = "usb4-rdma")]
    let usb4_opt = lookup_usb4_inner(send_hptr, send_len, recv_hptr, recv_len);
    let comm_cl = Arc::clone(comm);
    let reads = [post_w.handle.clone(), pre_w.handle.clone()];
    let mut writes = vec![delta.handle.clone(), residual.handle.clone()];
    let has_norm = normed.is_some();
    let has_qs = q8_qs.is_some();
    let has_sc = q8_scales.is_some();
    let has_sm = q8_sums.is_some();
    if let Some(n) = normed {
        writes.push(n.handle.clone());
    }
    if let Some(q) = q8_qs {
        writes.push(q.handle.clone());
    }
    if let Some(s) = q8_scales {
        writes.push(s.handle.clone());
    }
    if let Some(m) = q8_sums {
        writes.push(m.handle.clone());
    }
    let res = unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            &reads,
            &writes,
            move |stream, reads, writes, capturing| {
                if capturing {
                    return Err(hiprtc_err(
                        "fused RDMA post_add_pre_rms_norm disallowed during capture",
                    ));
                }
                let stream: HipStream = stream.cast();
                let pw_ptr: HipDevicePtr = reads[0].ptr.cast();
                let prw_ptr: HipDevicePtr = reads[1].ptr.cast();
                let d_ptr: HipDevicePtr = writes[0].ptr.cast();
                let r_ptr: HipDevicePtr = writes[1].ptr.cast();
                let mut wi = 2usize;
                let n_ptr: HipDevicePtr = if has_norm {
                    let p = writes[wi].ptr.cast();
                    wi += 1;
                    p
                } else {
                    d_ptr
                };
                let qq_ptr: HipDevicePtr = if has_qs {
                    let p = writes[wi].ptr.cast();
                    wi += 1;
                    p
                } else {
                    d_ptr
                };
                let qs_ptr: HipDevicePtr = if has_sc {
                    let p = writes[wi].ptr.cast();
                    wi += 1;
                    p
                } else {
                    d_ptr
                };
                let qm_ptr: HipDevicePtr = if has_sm { writes[wi].ptr.cast() } else { d_ptr };
                if pw_ptr.is_null()
                    || prw_ptr.is_null()
                    || d_ptr.is_null()
                    || r_ptr.is_null()
                    || n_ptr.is_null()
                    || qq_ptr.is_null()
                    || qs_ptr.is_null()
                    || qm_ptr.is_null()
                {
                    return Err(hiprtc_err(
                        "fused RDMA post_add_pre_rms_norm received null ptr",
                    ));
                }
                let send_dptr = send_d_addr as HipDevicePtr;
                let recv_dptr = recv_d_addr as HipDevicePtr;
                #[cfg(feature = "usb4-rdma")]
                let (peer_arg, deferred_refill) = if rows >= 64
                    && let Some(ref u) = usb4_opt
                    && let Some(p) = exec_prefill_quant_or_tiled_add(
                        rt,
                        u,
                        stream,
                        d_ptr,
                        send_d_addr,
                        send_len,
                        recv_d_addr,
                        recv_len,
                        n_f32,
                    )? {
                    (p, false)
                } else {
                    rt.pack_bf16_and_sync(
                        stream,
                        d_ptr,
                        send_dptr,
                        n_pairs,
                        vec4_grid_for(n_pairs, d_ptr as usize, send_d_addr),
                    )?;
                    let (remote_off, dr) = if let Some(ref u) = usb4_opt {
                        (
                            u.exchange_peer_mr_no_refill(n_bytes).map_err(|e| {
                                ServerError::Generic {
                                    reason: format!("rdma exchange failed: {e}"),
                                    backtrace: Default::default(),
                                }
                            })?,
                            true,
                        )
                    } else {
                        (
                            comm_cl.exchange_peer_mr_raw(n_bytes).map_err(|e| {
                                ServerError::Generic {
                                    reason: format!("rdma exchange failed: {e}"),
                                    backtrace: Default::default(),
                                }
                            })?,
                            false,
                        )
                    };
                    (recv_dptr.cast::<u8>().add(remote_off).cast::<c_void>(), dr)
                };
                #[cfg(not(feature = "usb4-rdma"))]
                let peer_arg = {
                    rt.pack_bf16_and_sync(
                        stream,
                        d_ptr,
                        send_dptr,
                        n_pairs,
                        vec4_grid_for(n_pairs, d_ptr as usize, send_d_addr),
                    )?;
                    let remote_off = comm_cl.exchange_peer_mr_raw(n_bytes).map_err(|e| {
                        ServerError::Generic {
                            reason: format!("rdma exchange failed: {e}"),
                            backtrace: Default::default(),
                        }
                    })?;
                    recv_dptr.cast::<u8>().add(remote_off).cast::<c_void>()
                };
                let mut p_del = d_ptr;
                let mut p_pr = peer_arg;
                let mut p_pw = pw_ptr;
                let mut p_res = r_ptr;
                let mut p_prw = prw_ptr;
                let mut p_nrm = n_ptr;
                let mut p_qq = qq_ptr;
                let mut p_qs = qs_ptr;
                let mut p_qm = qm_ptr;
                let mut p_cols = cols as c_int;
                let mut p_peps = post_eps;
                let mut p_preps = pre_eps;
                let mut p_sc = out_scale;
                let mut p_fwht = c_int::from(do_fwht);
                let mut p_mode = q8_mode;
                let mut params: [*mut c_void; 15] = [
                    (&mut p_del as *mut HipDevicePtr).cast(),
                    (&mut p_pr as *mut HipDevicePtr).cast(),
                    (&mut p_pw as *mut HipDevicePtr).cast(),
                    (&mut p_res as *mut HipDevicePtr).cast(),
                    (&mut p_prw as *mut HipDevicePtr).cast(),
                    (&mut p_nrm as *mut HipDevicePtr).cast(),
                    (&mut p_qq as *mut HipDevicePtr).cast(),
                    (&mut p_qs as *mut HipDevicePtr).cast(),
                    (&mut p_qm as *mut HipDevicePtr).cast(),
                    (&mut p_cols as *mut c_int).cast(),
                    (&mut p_peps as *mut f32).cast(),
                    (&mut p_preps as *mut f32).cast(),
                    (&mut p_sc as *mut f32).cast(),
                    (&mut p_fwht as *mut c_int).cast(),
                    (&mut p_mode as *mut c_int).cast(),
                ];
                let launch_res = rt
                    .launch_on_stream(
                        stream,
                        "fused_post_add_comm_bf16_scale_pre_rms_norm_w32",
                        (rows as u32, 1, 1),
                        (256, 1, 1),
                        &mut params,
                    )
                    .map_err(|()| {
                        hiprtc_err("fused_post_add_comm_bf16_scale_pre_rms_norm_w32 failed")
                    });
                #[cfg(feature = "usb4-rdma")]
                if deferred_refill && let Some(ref u) = usb4_opt {
                    let refill_res = u
                        .finish_imm_recv_refill()
                        .map_err(|e| ServerError::Generic {
                            reason: format!("rdma recv refill failed: {e}"),
                            backtrace: Default::default(),
                        });
                    launch_res?;
                    return refill_res;
                }
                launch_res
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
