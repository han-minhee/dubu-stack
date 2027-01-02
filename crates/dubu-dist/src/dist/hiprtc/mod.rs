use std::ffi::{c_int, c_uint, c_void};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use cubecl::hip::compute::HipServer;
use cubecl::server::{Handle, ServerError};

use dubu_kernels::kernels::backend::{Device, GpuBuffer};
#[cfg(feature = "usb4-rdma")]
use dubu_kernels::kernels::hiprtc::HiprtcRuntime;
use dubu_kernels::kernels::hiprtc::ffi::{
    HIP_ERROR_NOT_READY, HIP_HOST_REGISTER_MAPPED, HIP_MEMCPY_DEVICE_TO_HOST,
    HIP_MEMCPY_HOST_TO_DEVICE, HIP_SUCCESS, HipDevicePtr, HipStream,
};
use dubu_kernels::kernels::hiprtc::{
    can_use_hiprtc, can_use_hiprtc_in_graph, enqueue_noscratch, enqueue_noscratch_dyn, hiprtc_err,
    runtime,
};

mod fused_exchange;
mod norm_exchange;
mod rdma;
mod tiled_quant;

pub use fused_exchange::*;
pub use norm_exchange::*;
use rdma::get_or_register_rdma_mrs;
#[cfg(feature = "usb4-rdma")]
use rdma::get_or_register_rdma_mrs_explicit;
#[cfg(all(target_os = "linux", feature = "usb4-rdma"))]
pub use rdma::unregister_rdma_mr;
pub use tiled_quant::*;

#[cfg(feature = "usb4-rdma")]
pub(super) fn lookup_usb4_inner(
    send_hptr: *mut u8,
    send_len: usize,
    recv_hptr: *const u8,
    recv_len: usize,
) -> Option<Arc<crate::dist::usb4::Usb4Inner>> {
    crate::dist::usb4::Usb4Comm::lookup_fast_handle((send_hptr, send_len, recv_hptr, recv_len))
}

#[inline]
pub(super) fn vec4_grid_for(n_pairs: usize, a: usize, b: usize) -> u32 {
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
