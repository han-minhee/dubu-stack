use super::*;

#[cfg(feature = "usb4-rdma")]
fn lookup_usb4_inner(
    send_hptr: *mut u8,
    send_len: usize,
    recv_hptr: *const u8,
    recv_len: usize,
) -> Option<Arc<crate::dist::usb4::Usb4Inner>> {
    crate::dist::usb4::Usb4Comm::lookup_fast_handle((send_hptr, send_len, recv_hptr, recv_len))
}

#[inline]
fn vec4_grid_for(n_pairs: usize, a: usize, b: usize) -> u32 {
    if n_pairs.is_multiple_of(4) && (a & 15) == 0 && (b & 15) == 0 {
        (n_pairs / 4).div_ceil(256).max(1) as u32
    } else {
        n_pairs.div_ceil(256).max(1) as u32
    }
}

/// Zero-copy UMA TP2 BF16 RDMA exchange for `&dyn CommBackend` callers via `Usb4Comm`'s
/// MR-keyed handle registry + `hipHostRegister` + coherent UMA doorbell.
///
/// Overlaps standing immediate-receive refill with GPU epilogue execution when backed by
/// `Usb4Inner`. Returns `Ok(None)` when ineligible so callers fall back transparently.
pub fn try_dist_exchange_bf16_hip_dyn(
    dev: &Device,
    comm: &dyn crate::dist::CommBackend,
    buf: &GpuBuffer,
    tx_buf: &GpuBuffer,
    rx_buf: &GpuBuffer,
    len: usize,
    inplace_add: bool,
) -> Result<Option<bool>, String> {
    #[cfg(not(feature = "usb4-rdma"))]
    {
        let _ = (dev, comm, buf, tx_buf, rx_buf, len, inplace_add);
        Ok(None)
    }
    #[cfg(feature = "usb4-rdma")]
    {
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
        let Some(usb4) = lookup_usb4_inner(send_hptr, send_len, recv_hptr, recv_len) else {
            return Ok(None);
        };
        let Some(rt) = runtime() else {
            return Ok(None);
        };
        let Some((send_d_addr, recv_d_addr)) =
            get_or_register_rdma_mrs_explicit(rt.api, send_hptr, send_len, recv_hptr, recv_len)
                .map(|(s, r)| (s as usize, r as usize))
        else {
            return Ok(None);
        };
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
                    let send_dptr = send_d_addr as HipDevicePtr;
                    let recv_dptr = recv_d_addr as HipDevicePtr;
                    rt.pack_bf16_and_sync(
                        stream,
                        buf_ptr,
                        send_dptr,
                        n_pairs,
                        vec4_grid_for(n_pairs, buf_ptr as usize, send_d_addr),
                    )?;
                    let remote_off = usb4.exchange_peer_mr_no_refill(n_bytes).map_err(|e| {
                        ServerError::Generic {
                            reason: format!("rdma exchange failed: {e}"),
                            backtrace: Default::default(),
                        }
                    })?;
                    let peer_dptr = recv_dptr.cast::<u8>().add(remote_off).cast::<c_void>();
                    let np_i32 = n_pairs as c_int;
                    let launch_res = if inplace_add {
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
                            (
                                vec4_grid_for(n_pairs, buf_ptr as usize, peer_dptr as usize),
                                1,
                                1,
                            ),
                            (256, 1, 1),
                            &mut add_params,
                        )
                        .map_err(|()| hiprtc_err("add_f32_with_bf16_u32_fast failed"))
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
                            (
                                vec4_grid_for(n_pairs, peer_dptr as usize, rx_ptr as usize),
                                1,
                                1,
                            ),
                            (256, 1, 1),
                            &mut cpy_params,
                        )
                        .map_err(|()| hiprtc_err("copy_u32_fast failed"))
                    };
                    // Overlap CPU standing recv refill with GPU execution of the consumer kernel.
                    let refill_res =
                        usb4.finish_imm_recv_refill()
                            .map_err(|e| ServerError::Generic {
                                reason: format!("rdma recv refill failed: {e}"),
                                backtrace: Default::default(),
                            });
                    launch_res?;
                    refill_res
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
}

/// Zero-copy UMA PP2 BF16 send directly out of `hipHostRegister`-mapped `send_mr`.
pub fn try_dist_pp_send_bf16_hip_dyn(
    dev: &Device,
    comm: &dyn crate::dist::CommBackend,
    dst_rank: usize,
    tag: u64,
    residual: &GpuBuffer,
    len: usize,
) -> Result<Option<bool>, String> {
    #[cfg(not(feature = "usb4-rdma"))]
    {
        let _ = (dev, comm, dst_rank, tag, residual, len);
        Ok(None)
    }
    #[cfg(feature = "usb4-rdma")]
    {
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
        if n_bytes > send_len || n_bytes > recv_len {
            return Ok(None);
        }
        let Some(usb4) = lookup_usb4_inner(send_hptr, send_len, recv_hptr, recv_len) else {
            return Ok(None);
        };
        let Some(rt) = runtime() else {
            return Ok(None);
        };
        let Some((send_d_addr, _recv_d_addr)) =
            get_or_register_rdma_mrs_explicit(rt.api, send_hptr, send_len, recv_hptr, recv_len)
                .map(|(s, r)| (s as usize, r as usize))
        else {
            return Ok(None);
        };
        let reads = [residual.handle.clone()];
        let res = unsafe {
            dev.client.enqueue_external::<HipServer, ()>(
                &reads,
                &[],
                move |stream, reads, _writes, capturing| {
                    if capturing {
                        return Err(hiprtc_err("PP2 RDMA send cannot run during graph capture"));
                    }
                    let stream: HipStream = stream.cast();
                    let res_ptr = reads[0].ptr.cast::<c_void>();
                    if res_ptr.is_null() {
                        return Err(hiprtc_err("PP2 RDMA send received null device pointer"));
                    }
                    rt.pack_bf16_and_sync(
                        stream,
                        res_ptr,
                        send_d_addr as HipDevicePtr,
                        n_pairs,
                        vec4_grid_for(n_pairs, res_ptr as usize, send_d_addr),
                    )?;
                    usb4.send_mr_raw(dst_rank, tag, n_bytes)
                        .map_err(|e| ServerError::Generic {
                            reason: format!("pp2 rdma send failed: {e}"),
                            backtrace: Default::default(),
                        })
                },
            )
        };
        match res {
            Ok(()) => {
                dev.record_launch();
                dev.hal_progress().mark_all_completed_up_to_submitted();
                Ok(Some(true))
            }
            Err(e) => Err(format!("{e:?}")),
        }
    }
}

/// Zero-copy UMA PP2 BF16 receive directly from `hipHostRegister`-mapped `recv_mr` into `residual`.
pub fn try_dist_pp_recv_bf16_hip_dyn(
    dev: &Device,
    comm: &dyn crate::dist::CommBackend,
    src_rank: usize,
    tag: u64,
    residual: &GpuBuffer,
    len: usize,
) -> Result<Option<bool>, String> {
    #[cfg(not(feature = "usb4-rdma"))]
    {
        let _ = (dev, comm, src_rank, tag, residual, len);
        Ok(None)
    }
    #[cfg(feature = "usb4-rdma")]
    {
        if tag == 0
            || !can_use_hiprtc(dev)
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
        if n_bytes > send_len || n_bytes > recv_len {
            return Ok(None);
        }
        let Some(usb4) = lookup_usb4_inner(send_hptr, send_len, recv_hptr, recv_len) else {
            return Ok(None);
        };
        let Some(rt) = runtime() else {
            return Ok(None);
        };
        if !rt.has_fn("unpack_bf16_u32_to_f32_fast") {
            return Ok(None);
        }
        let Some((_send_d_addr, recv_d_addr)) =
            get_or_register_rdma_mrs_explicit(rt.api, send_hptr, send_len, recv_hptr, recv_len)
                .map(|(s, r)| (s as usize, r as usize))
        else {
            return Ok(None);
        };
        let writes = [residual.handle.clone()];
        let res = unsafe {
            dev.client.enqueue_external::<HipServer, ()>(
                &[],
                &writes,
                move |stream, _reads, writes, capturing| {
                    if capturing {
                        return Err(hiprtc_err("PP2 RDMA recv cannot run during graph capture"));
                    }
                    let stream: HipStream = stream.cast();
                    let res_ptr = writes[0].ptr.cast::<c_void>();
                    if res_ptr.is_null() {
                        return Err(hiprtc_err("PP2 RDMA recv received null device pointer"));
                    }
                    usb4.recv_mr_raw(src_rank, tag, n_bytes)
                        .map_err(|e| ServerError::Generic {
                            reason: format!("pp2 rdma recv failed: {e}"),
                            backtrace: Default::default(),
                        })?;
                    let mut p_src = recv_d_addr as HipDevicePtr;
                    let mut p_dst = res_ptr;
                    let mut p_np = n_pairs as c_int;
                    let mut params: [*mut c_void; 3] = [
                        (&mut p_src as *mut HipDevicePtr).cast(),
                        (&mut p_dst as *mut HipDevicePtr).cast(),
                        (&mut p_np as *mut c_int).cast(),
                    ];
                    rt.launch_on_stream(
                        stream,
                        "unpack_bf16_u32_to_f32_fast",
                        (vec4_grid_for(n_pairs, recv_d_addr, res_ptr as usize), 1, 1),
                        (256, 1, 1),
                        &mut params,
                    )
                    .map_err(|()| hiprtc_err("unpack_bf16_u32_to_f32_fast failed"))?;
                    // Ensure recv_mr read completes before any subsequent recv reuses offset 0.
                    rt.sync_stream_fast(stream)
                        .map_err(|()| hiprtc_err("PP2 RDMA unpack stream sync failed"))
                },
            )
        };
        match res {
            Ok(()) => {
                dev.record_launch();
                dev.hal_progress().mark_all_completed_up_to_submitted();
                Ok(Some(true))
            }
            Err(e) => Err(format!("{e:?}")),
        }
    }
}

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
    #[cfg(feature = "usb4-rdma")]
    let usb4_opt = lookup_usb4_inner(send_hptr, send_len, recv_hptr, recv_len);
    #[cfg(not(feature = "usb4-rdma"))]
    let _usb4_opt: Option<()> = None;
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
                        comm_cl.exchange_peer_mr_raw(n_bytes).map_err(|e| {
                            ServerError::Generic {
                                reason: format!("rdma exchange failed: {e}"),
                                backtrace: Default::default(),
                            }
                        })?,
                        false,
                    );
                    let peer_dptr = recv_dptr.cast::<u8>().add(remote_off).cast::<c_void>();

                    let launch_res = if inplace_add {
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
                        .map_err(|()| hiprtc_err("add_f32_with_bf16_u32_fast failed"))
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
                        .map_err(|()| hiprtc_err("copy_u32_fast failed"))
                    };
                    #[cfg(feature = "usb4-rdma")]
                    if deferred_refill && let Some(ref u) = usb4_opt {
                        let refill_res =
                            u.finish_imm_recv_refill()
                                .map_err(|e| ServerError::Generic {
                                    reason: format!("rdma recv refill failed: {e}"),
                                    backtrace: Default::default(),
                                });
                        launch_res?;
                        return refill_res;
                    }
                    let _ = deferred_refill;
                    launch_res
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
                let launch_res = rt
                    .launch_on_stream(
                        stream,
                        "dsv41_mhc_post_add_peer_bf16_w32",
                        (post_grid, 1, 1),
                        (256, 1, 1),
                        &mut params,
                    )
                    .map_err(|()| hiprtc_err("dsv41_mhc_post_add_peer_bf16_w32 failed"));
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

/// Prefill-only (`B >= 64`) quantized AllReduce wire format selection (`DUBU_DIST_PREFILL_QUANT`).
///
/// Defaults to `FwhtI8` (self-describing `DQW1` header with exact `<= 2%` residual L2 fallback
/// to BF16). Set `DUBU_DIST_PREFILL_QUANT=off|0|bf16` to force raw BF16 or `i4` for opt-in INT4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistPrefillQuantMode {
    Off,
    FwhtI8,
    FwhtI4,
}

impl DistPrefillQuantMode {
    pub fn as_fmt_code(self) -> Option<c_int> {
        match self {
            Self::Off => None,
            Self::FwhtI8 => Some(1),
            Self::FwhtI4 => Some(2),
        }
    }
}

pub fn dist_prefill_quant_mode() -> DistPrefillQuantMode {
    static MODE: OnceLock<DistPrefillQuantMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DUBU_DIST_PREFILL_QUANT") {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "false" | "bf16" | "none" => DistPrefillQuantMode::Off,
            "i4" | "int4" | "q4" => DistPrefillQuantMode::FwhtI4,
            "i8" | "int8" | "q8" | "1" | "" => DistPrefillQuantMode::FwhtI8,
            _ => DistPrefillQuantMode::FwhtI8,
        },
        Err(_) => DistPrefillQuantMode::FwhtI8,
    })
}

fn dist_tile_tp_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DUBU_DIST_TILE_TP").ok().as_deref() == Some("1"))
}

/// Execute either FWHT-32 INT8/INT4 quantized prefill AR (with `<= 2%` residual BF16 fallback)
/// or two-tile Async Tile-TP2 BF16 AR directly into `delta`, returning `Ok(Some(null_mut()))`
/// when handled so fused epilogue kernels skip re-reading `peer_bf16`.
#[cfg(feature = "usb4-rdma")]
#[allow(clippy::too_many_arguments)]
unsafe fn exec_prefill_quant_or_tiled_add(
    rt: &HiprtcRuntime,
    usb4: &crate::dist::usb4::Usb4Inner,
    stream: HipStream,
    d_ptr: HipDevicePtr,
    send_d_addr: usize,
    send_len: usize,
    recv_d_addr: usize,
    recv_len: usize,
    n_f32: usize,
) -> Result<Option<HipDevicePtr>, ServerError> {
    let qmode = dist_prefill_quant_mode();
    let recv_dptr = recv_d_addr as HipDevicePtr;
    if let Some(req_fmt) = qmode.as_fmt_code()
        && n_f32 >= 64 * 32
        && n_f32.is_multiple_of(32)
        && rt.has_fn("pack_fwht32_quant_prefill_doorbell_gs")
        && rt.has_fn("pack_bf16_hdr_doorbell_gs")
        && rt.has_fn("add_f32_with_peer_quant_hdr_w32")
        && rt.doorbell.is_some()
        && 16usize.saturating_add(n_f32 * 2) <= send_len
        && 16usize.saturating_add(n_f32 * 2) <= recv_len / 2
    {
        let n_pairs = n_f32 / 2;
        let n_blk = n_f32 / 32;
        let send_dptr = send_d_addr as HipDevicePtr;
        let wire_bytes = unsafe {
            rt.pack_quant_prefill_and_sync(
                stream,
                d_ptr,
                send_dptr,
                n_f32,
                req_fmt,
                DIST_QUANT_MAX_REL_ERR_SQ,
                vec4_grid_for(n_pairs, d_ptr as usize, send_d_addr + 16),
            )?
        };
        let remote_off =
            usb4.exchange_peer_mr_no_refill(wire_bytes)
                .map_err(|e| ServerError::Generic {
                    reason: format!("quant rdma exchange failed: {e}"),
                    backtrace: Default::default(),
                })?;
        let peer_dptr = unsafe { recv_dptr.cast::<u8>().add(remote_off).cast::<c_void>() };
        let mut p_dst = d_ptr;
        let mut p_peer = peer_dptr;
        let mut p_ne = n_f32 as c_int;
        let mut params: [*mut c_void; 3] = [
            (&mut p_dst as *mut HipDevicePtr).cast(),
            (&mut p_peer as *mut HipDevicePtr).cast(),
            (&mut p_ne as *mut c_int).cast(),
        ];
        let launch_res = unsafe {
            rt.launch_on_stream(
                stream,
                "add_f32_with_peer_quant_hdr_w32",
                (n_blk.div_ceil(8).max(1) as u32, 1, 1),
                (256, 1, 1),
                &mut params,
            )
        }
        .map_err(|()| hiprtc_err("add_f32_with_peer_quant_hdr_w32 failed"));
        let refill_res = usb4
            .finish_imm_recv_refill()
            .map_err(|e| ServerError::Generic {
                reason: format!("rdma recv refill failed: {e}"),
                backtrace: Default::default(),
            });
        launch_res?;
        refill_res?;
        return Ok(Some(std::ptr::null_mut()));
    }
    if dist_tile_tp_enabled()
        && n_f32 >= 64 * 32
        && n_f32.is_multiple_of(8)
        && rt.doorbell.is_some()
    {
        let half_elems = n_f32 / 2;
        let half_pairs = half_elems / 2;
        let half_bytes = half_elems * 2;
        let send_slot1_off = (half_bytes + 15) & !15usize;
        if send_slot1_off.saturating_add(half_bytes) <= send_len && half_bytes <= recv_len / 2 {
            let buf0_ptr = d_ptr.cast::<u8>();
            let buf1_ptr = unsafe { buf0_ptr.add(half_elems * 4) };
            let send0_dptr = send_d_addr as HipDevicePtr;
            let send1_dptr = (send_d_addr + send_slot1_off) as HipDevicePtr;
            if let (Some(seq0), Some(seq1)) = (
                unsafe {
                    rt.pack_bf16_async_doorbell(
                        stream,
                        buf0_ptr.cast(),
                        send0_dptr,
                        half_pairs,
                        vec4_grid_for(half_pairs, buf0_ptr as usize, send_d_addr),
                    )?
                },
                unsafe {
                    rt.pack_bf16_async_doorbell(
                        stream,
                        buf1_ptr.cast(),
                        send1_dptr,
                        half_pairs,
                        vec4_grid_for(half_pairs, buf1_ptr as usize, send_d_addr + send_slot1_off),
                    )?
                },
            ) {
                unsafe { rt.wait_doorbell_seq(stream, seq0)? };
                let remote0 = usb4
                    .exchange_peer_mr_at_offset(0, half_bytes)
                    .map_err(|e| ServerError::Generic {
                        reason: format!("tiled rdma exchange tile 0 failed: {e}"),
                        backtrace: Default::default(),
                    })?;
                let peer0 = unsafe { recv_dptr.cast::<u8>().add(remote0).cast::<c_void>() };
                let mut p_dst0: HipDevicePtr = buf0_ptr.cast();
                let mut p_peer0 = peer0;
                let mut p_np0 = half_pairs as c_int;
                let mut add0_params: [*mut c_void; 3] = [
                    (&mut p_dst0 as *mut HipDevicePtr).cast(),
                    (&mut p_peer0 as *mut HipDevicePtr).cast(),
                    (&mut p_np0 as *mut c_int).cast(),
                ];
                let add0_res = unsafe {
                    rt.launch_on_stream(
                        stream,
                        "add_f32_with_bf16_u32_fast",
                        (
                            vec4_grid_for(half_pairs, buf0_ptr as usize, peer0 as usize),
                            1,
                            1,
                        ),
                        (256, 1, 1),
                        &mut add0_params,
                    )
                }
                .map_err(|()| hiprtc_err("add_f32_with_bf16_u32_fast tile 0 failed"));
                let refill0 = usb4
                    .finish_imm_recv_refill()
                    .map_err(|e| ServerError::Generic {
                        reason: format!("rdma recv refill tile 0 failed: {e}"),
                        backtrace: Default::default(),
                    });
                add0_res?;
                refill0?;

                unsafe { rt.wait_doorbell_seq(stream, seq1)? };
                let remote1 = usb4
                    .exchange_peer_mr_at_offset(send_slot1_off, half_bytes)
                    .map_err(|e| ServerError::Generic {
                        reason: format!("tiled rdma exchange tile 1 failed: {e}"),
                        backtrace: Default::default(),
                    })?;
                let peer1 = unsafe { recv_dptr.cast::<u8>().add(remote1).cast::<c_void>() };
                let mut p_dst1: HipDevicePtr = buf1_ptr.cast();
                let mut p_peer1 = peer1;
                let mut p_np1 = half_pairs as c_int;
                let mut add1_params: [*mut c_void; 3] = [
                    (&mut p_dst1 as *mut HipDevicePtr).cast(),
                    (&mut p_peer1 as *mut HipDevicePtr).cast(),
                    (&mut p_np1 as *mut c_int).cast(),
                ];
                let add1_res = unsafe {
                    rt.launch_on_stream(
                        stream,
                        "add_f32_with_bf16_u32_fast",
                        (
                            vec4_grid_for(half_pairs, buf1_ptr as usize, peer1 as usize),
                            1,
                            1,
                        ),
                        (256, 1, 1),
                        &mut add1_params,
                    )
                }
                .map_err(|()| hiprtc_err("add_f32_with_bf16_u32_fast tile 1 failed"));
                let refill1 = usb4
                    .finish_imm_recv_refill()
                    .map_err(|e| ServerError::Generic {
                        reason: format!("rdma recv refill tile 1 failed: {e}"),
                        backtrace: Default::default(),
                    });
                add1_res?;
                refill1?;
                return Ok(Some(std::ptr::null_mut()));
            }
        }
    }
    Ok(None)
}

/// Default maximum relative residual L2 norm (`||x - deq||_2 / ||x||_2 <= 0.02`) before
/// automatically falling back to BF16 with a `DQW1` self-describing header.
pub const DIST_QUANT_MAX_REL_ERR_SQ: f32 = 0.02 * 0.02;

/// Prefill-only (`len >= 64 * 32`) FWHT-32 INT8/INT4 quantized TP2 in-place AllReduce with
/// self-describing 16 B `DQW1` header and exact `<= 2%` residual L2 norm BF16 fallback.
pub fn try_dist_exchange_quant_prefill_hip(
    dev: &Device,
    comm: &dyn crate::dist::CommBackend,
    buf: &GpuBuffer,
    len: usize,
    mode: DistPrefillQuantMode,
) -> Result<Option<bool>, String> {
    #[cfg(not(feature = "usb4-rdma"))]
    {
        let _ = (dev, comm, buf, len, mode);
        Ok(None)
    }
    #[cfg(feature = "usb4-rdma")]
    {
        let Some(req_fmt) = mode.as_fmt_code() else {
            return Ok(None);
        };
        if !can_use_hiprtc(dev)
            || comm.world_size() != 2
            || !matches!(comm.wire_dtype(), crate::dist::WireDType::Bf16)
            || len < 64 * 32
            || !len.is_multiple_of(32)
        {
            return Ok(None);
        }
        let Some((send_hptr, send_len, recv_hptr, recv_len)) = comm.rdma_mr_ptrs() else {
            return Ok(None);
        };
        // Worst case is BF16 fallback: 16 B header + len * 2 B.
        let max_wire_bytes = 16usize.saturating_add(len * 2);
        if max_wire_bytes > send_len || max_wire_bytes > recv_len / 2 {
            return Ok(None);
        }
        let Some(usb4) = lookup_usb4_inner(send_hptr, send_len, recv_hptr, recv_len) else {
            return Ok(None);
        };
        let Some(rt) = runtime() else {
            return Ok(None);
        };
        if !rt.has_fn("pack_fwht32_quant_prefill_doorbell_gs")
            || !rt.has_fn("pack_bf16_hdr_doorbell_gs")
            || !rt.has_fn("add_f32_with_peer_quant_hdr_w32")
            || rt.doorbell.is_none()
        {
            return Ok(None);
        }
        let Some((send_d_addr, recv_d_addr)) =
            get_or_register_rdma_mrs_explicit(rt.api, send_hptr, send_len, recv_hptr, recv_len)
                .map(|(s, r)| (s as usize, r as usize))
        else {
            return Ok(None);
        };
        let n_blk = len / 32;
        let n_pairs = len / 2;
        let writes = [buf.handle.clone()];
        let res = unsafe {
            dev.client.enqueue_external::<HipServer, ()>(
                &[],
                &writes,
                move |stream, _reads, writes, capturing| {
                    if capturing {
                        return Err(hiprtc_err(
                            "quant prefill RDMA exchange cannot run during graph capture",
                        ));
                    }
                    let stream: HipStream = stream.cast();
                    let buf_ptr = writes[0].ptr.cast::<c_void>();
                    if buf_ptr.is_null() {
                        return Err(hiprtc_err("quant prefill RDMA received null device ptr"));
                    }
                    let send_dptr = send_d_addr as HipDevicePtr;
                    let recv_dptr = recv_d_addr as HipDevicePtr;
                    let wire_bytes = rt.pack_quant_prefill_and_sync(
                        stream,
                        buf_ptr,
                        send_dptr,
                        len,
                        req_fmt,
                        DIST_QUANT_MAX_REL_ERR_SQ,
                        vec4_grid_for(n_pairs, buf_ptr as usize, send_d_addr + 16),
                    )?;
                    let remote_off = usb4.exchange_peer_mr_no_refill(wire_bytes).map_err(|e| {
                        ServerError::Generic {
                            reason: format!("quant rdma exchange failed: {e}"),
                            backtrace: Default::default(),
                        }
                    })?;
                    let peer_dptr = recv_dptr.cast::<u8>().add(remote_off).cast::<c_void>();
                    let mut p_dst = buf_ptr;
                    let mut p_peer = peer_dptr;
                    let mut p_ne = len as c_int;
                    let mut params: [*mut c_void; 3] = [
                        (&mut p_dst as *mut HipDevicePtr).cast(),
                        (&mut p_peer as *mut HipDevicePtr).cast(),
                        (&mut p_ne as *mut c_int).cast(),
                    ];
                    let launch_res = rt
                        .launch_on_stream(
                            stream,
                            "add_f32_with_peer_quant_hdr_w32",
                            (n_blk.div_ceil(8).max(1) as u32, 1, 1),
                            (256, 1, 1),
                            &mut params,
                        )
                        .map_err(|()| hiprtc_err("add_f32_with_peer_quant_hdr_w32 failed"));
                    let refill_res =
                        usb4.finish_imm_recv_refill()
                            .map_err(|e| ServerError::Generic {
                                reason: format!("rdma recv refill failed: {e}"),
                                backtrace: Default::default(),
                            });
                    launch_res?;
                    refill_res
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
}

/// Async Tile-TP2 BF16 in-place AllReduce for prefill (`len >= 64 * 32`):
/// splits the payload into two non-overlapping ping-pong `send_mr` tiles so the GPU packs
/// tile 1 asynchronously while the CPU/NIC exchanges tile 0 over USB4-RDMA.
pub fn try_dist_exchange_bf16_tiled_hip(
    dev: &Device,
    comm: &dyn crate::dist::CommBackend,
    buf: &GpuBuffer,
    len: usize,
) -> Result<Option<bool>, String> {
    #[cfg(not(feature = "usb4-rdma"))]
    {
        let _ = (dev, comm, buf, len);
        Ok(None)
    }
    #[cfg(feature = "usb4-rdma")]
    {
        if !can_use_hiprtc(dev)
            || comm.world_size() != 2
            || !matches!(comm.wire_dtype(), crate::dist::WireDType::Bf16)
            || len < 64 * 32
            || !len.is_multiple_of(8)
        {
            return Ok(None);
        }
        let Some((send_hptr, send_len, recv_hptr, recv_len)) = comm.rdma_mr_ptrs() else {
            return Ok(None);
        };
        let half_elems = len / 2;
        let half_pairs = half_elems / 2;
        let half_bytes = half_elems * 2;
        let send_slot1_off = (half_bytes + 15) & !15usize;
        if send_slot1_off.saturating_add(half_bytes) > send_len || half_bytes > recv_len / 2 {
            return Ok(None);
        }
        let Some(usb4) = lookup_usb4_inner(send_hptr, send_len, recv_hptr, recv_len) else {
            return Ok(None);
        };
        let Some(rt) = runtime() else {
            return Ok(None);
        };
        if rt.doorbell.is_none() {
            return Ok(None);
        }
        let Some((send_d_addr, recv_d_addr)) =
            get_or_register_rdma_mrs_explicit(rt.api, send_hptr, send_len, recv_hptr, recv_len)
                .map(|(s, r)| (s as usize, r as usize))
        else {
            return Ok(None);
        };
        let writes = [buf.handle.clone()];
        let res = unsafe {
            dev.client.enqueue_external::<HipServer, ()>(
                &[],
                &writes,
                move |stream, _reads, writes, capturing| {
                    if capturing {
                        return Err(hiprtc_err(
                            "tiled RDMA exchange cannot run during graph capture",
                        ));
                    }
                    let stream: HipStream = stream.cast();
                    let buf0_ptr = writes[0].ptr.cast::<u8>();
                    if buf0_ptr.is_null() {
                        return Err(hiprtc_err("tiled RDMA received null device ptr"));
                    }
                    let buf1_ptr = buf0_ptr.add(half_elems * 4);
                    let send0_dptr = send_d_addr as HipDevicePtr;
                    let send1_dptr = (send_d_addr + send_slot1_off) as HipDevicePtr;
                    let recv_dptr = recv_d_addr as HipDevicePtr;

                    let Some(seq0) = rt.pack_bf16_async_doorbell(
                        stream,
                        buf0_ptr.cast(),
                        send0_dptr,
                        half_pairs,
                        vec4_grid_for(half_pairs, buf0_ptr as usize, send_d_addr),
                    )?
                    else {
                        return Err(hiprtc_err("tiled RDMA doorbell unavailable"));
                    };
                    let Some(seq1) = rt.pack_bf16_async_doorbell(
                        stream,
                        buf1_ptr.cast(),
                        send1_dptr,
                        half_pairs,
                        vec4_grid_for(half_pairs, buf1_ptr as usize, send_d_addr + send_slot1_off),
                    )?
                    else {
                        return Err(hiprtc_err("tiled RDMA doorbell unavailable"));
                    };

                    // Tile 0 RDMA overlaps with tile 1 GPU packing.
                    rt.wait_doorbell_seq(stream, seq0)?;
                    let remote0 = usb4
                        .exchange_peer_mr_at_offset(0, half_bytes)
                        .map_err(|e| ServerError::Generic {
                            reason: format!("tiled rdma exchange tile 0 failed: {e}"),
                            backtrace: Default::default(),
                        })?;
                    let peer0 = recv_dptr.cast::<u8>().add(remote0).cast::<c_void>();
                    let mut p_dst0: HipDevicePtr = buf0_ptr.cast();
                    let mut p_peer0 = peer0;
                    let mut p_np0 = half_pairs as c_int;
                    let mut add0_params: [*mut c_void; 3] = [
                        (&mut p_dst0 as *mut HipDevicePtr).cast(),
                        (&mut p_peer0 as *mut HipDevicePtr).cast(),
                        (&mut p_np0 as *mut c_int).cast(),
                    ];
                    let add0_res = rt
                        .launch_on_stream(
                            stream,
                            "add_f32_with_bf16_u32_fast",
                            (
                                vec4_grid_for(half_pairs, buf0_ptr as usize, peer0 as usize),
                                1,
                                1,
                            ),
                            (256, 1, 1),
                            &mut add0_params,
                        )
                        .map_err(|()| hiprtc_err("add_f32_with_bf16_u32_fast tile 0 failed"));
                    let refill0 = usb4
                        .finish_imm_recv_refill()
                        .map_err(|e| ServerError::Generic {
                            reason: format!("rdma recv refill tile 0 failed: {e}"),
                            backtrace: Default::default(),
                        });
                    add0_res?;
                    refill0?;

                    rt.wait_doorbell_seq(stream, seq1)?;
                    let remote1 = usb4
                        .exchange_peer_mr_at_offset(send_slot1_off, half_bytes)
                        .map_err(|e| ServerError::Generic {
                            reason: format!("tiled rdma exchange tile 1 failed: {e}"),
                            backtrace: Default::default(),
                        })?;
                    let peer1 = recv_dptr.cast::<u8>().add(remote1).cast::<c_void>();
                    let mut p_dst1: HipDevicePtr = buf1_ptr.cast();
                    let mut p_peer1 = peer1;
                    let mut p_np1 = half_pairs as c_int;
                    let mut add1_params: [*mut c_void; 3] = [
                        (&mut p_dst1 as *mut HipDevicePtr).cast(),
                        (&mut p_peer1 as *mut HipDevicePtr).cast(),
                        (&mut p_np1 as *mut c_int).cast(),
                    ];
                    let add1_res = rt
                        .launch_on_stream(
                            stream,
                            "add_f32_with_bf16_u32_fast",
                            (
                                vec4_grid_for(half_pairs, buf1_ptr as usize, peer1 as usize),
                                1,
                                1,
                            ),
                            (256, 1, 1),
                            &mut add1_params,
                        )
                        .map_err(|()| hiprtc_err("add_f32_with_bf16_u32_fast tile 1 failed"));
                    let refill1 = usb4
                        .finish_imm_recv_refill()
                        .map_err(|e| ServerError::Generic {
                            reason: format!("rdma recv refill tile 1 failed: {e}"),
                            backtrace: Default::default(),
                        });
                    add1_res?;
                    refill1
                },
            )
        };
        match res {
            Ok(()) => {
                for _ in 0..4 {
                    dev.record_launch();
                }
                dev.hal_progress().mark_all_completed_up_to_submitted();
                Ok(Some(true))
            }
            Err(e) => Err(format!("{e:?}")),
        }
    }
}
