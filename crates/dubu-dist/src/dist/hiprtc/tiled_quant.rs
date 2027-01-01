use super::*;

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

pub(super) fn dist_tile_tp_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DUBU_DIST_TILE_TP").ok().as_deref() == Some("1"))
}

/// Execute either FWHT-32 INT8/INT4 quantized prefill AR (with `<= 2%` residual BF16 fallback)
/// or two-tile Async Tile-TP2 BF16 AR directly into `delta`, returning `Ok(Some(null_mut()))`
/// when handled so fused epilogue kernels skip re-reading `peer_bf16`.
#[cfg(feature = "usb4-rdma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn exec_prefill_quant_or_tiled_add(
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
