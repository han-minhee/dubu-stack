//! Auxiliary HIP stream and pack/unpack helpers for XDNA 2 NPU offload.

use super::arch::can_use_hiprtc;
use super::ffi::{
    HIP_ERROR_NOT_READY, HIP_EVENT_DISABLE_TIMING, HIP_STREAM_NON_BLOCKING, HIP_SUCCESS, HipApi,
    HipDevicePtr, HipEvent, HipStream,
};
use super::runtime::{enqueue_noscratch, hiprtc_err, runtime};
use crate::kernels::backend::{Device, GpuBuffer};
use std::ffi::{c_int, c_uint, c_void};
use std::sync::{Arc, Mutex, OnceLock};

struct XdnaAuxStream {
    stream: HipStream,
    ready_ev: HipEvent,
    lock: Mutex<()>,
}

// SAFETY: `XdnaAuxStream` lives inside a process-lifetime `OnceLock`, and all event/stream reuse
// is serialized by `lock`.
unsafe impl Send for XdnaAuxStream {}
unsafe impl Sync for XdnaAuxStream {}

fn xdna_aux_stream(api: &HipApi) -> Option<&'static XdnaAuxStream> {
    static AUX: OnceLock<Option<XdnaAuxStream>> = OnceLock::new();
    AUX.get_or_init(|| {
        let create_ev = api.hip_event_create_with_flags?;
        api.hip_event_record?;
        api.hip_stream_wait_event?;
        let mut stream: HipStream = std::ptr::null_mut();
        let mut created = false;
        if let Some(create_prio) = api.hip_stream_create_with_priority {
            let mut priority: std::ffi::c_int = -1;
            if let Some(range_fn) = api.hip_device_get_stream_priority_range {
                let mut least: std::ffi::c_int = 0;
                let mut greatest: std::ffi::c_int = 0;
                if unsafe { range_fn(&raw mut least, &raw mut greatest) } == HIP_SUCCESS {
                    priority = greatest;
                }
            }
            let rc = unsafe { create_prio(&raw mut stream, HIP_STREAM_NON_BLOCKING, priority) };
            if rc == HIP_SUCCESS && !stream.is_null() {
                created = true;
            } else {
                stream = std::ptr::null_mut();
            }
        }
        if !created
            && (unsafe { (api.hip_stream_create_with_flags)(&mut stream, HIP_STREAM_NON_BLOCKING) }
                != HIP_SUCCESS
                || stream.is_null())
        {
            return None;
        }
        let mut ready_ev: HipEvent = std::ptr::null_mut();
        if unsafe { create_ev(&mut ready_ev, HIP_EVENT_DISABLE_TIMING) } != HIP_SUCCESS
            || ready_ev.is_null()
        {
            return None;
        }
        Some(XdnaAuxStream {
            stream,
            ready_ev,
            lock: Mutex::new(()),
        })
    })
    .as_ref()
}

/// Launch GPU-side `f32 -> bfp16ebs8` packing directly from `x` into a HIP-mapped XDNA 2 BO.
/// If `outlier_stats_dev_addr != 0`, atomically accumulates `[clipped, nonzero, non_finite]` counts.
/// Synchronizes the active HIP stream before returning `true`.
#[allow(clippy::too_many_arguments)]
pub fn try_xdna_pack_x_f32_to_bfp16ebs8(
    dev: &Device,
    x: &GpuBuffer,
    dst_dev_addr: usize,
    m: usize,
    k: usize,
    m_pad: usize,
    k_pad: usize,
    outlier_stats_dev_addr: usize,
) -> bool {
    try_xdna_pack_x_f32_to_bfp16ebs8_offset(
        dev,
        x,
        dst_dev_addr,
        m,
        k,
        m_pad,
        k_pad,
        outlier_stats_dev_addr,
        0,
    )
}

/// Launch GPU-side `f32 -> bfp16ebs8` packing from row slice `x[row_offset..row_offset+m, :]`
/// into a HIP-mapped XDNA 2 BO or coherent pinned staging buffer.
/// If `outlier_stats_dev_addr != 0`, atomically accumulates `[clipped, nonzero, non_finite]` counts.
/// Synchronizes the active HIP stream before returning `true`.
#[allow(clippy::too_many_arguments)]
pub fn try_xdna_pack_x_f32_to_bfp16ebs8_offset(
    dev: &Device,
    x: &GpuBuffer,
    dst_dev_addr: usize,
    m: usize,
    k: usize,
    m_pad: usize,
    k_pad: usize,
    outlier_stats_dev_addr: usize,
    row_offset: usize,
) -> bool {
    if dst_dev_addr == 0 || m_pad == 0 || k_pad == 0 {
        return false;
    }
    let Ok(row_offset_u32) = u32::try_from(row_offset) else {
        return false;
    };
    let Some(rt) = runtime() else {
        return false;
    };
    if !rt.has_fn("dubu_xdna_pack_x_f32_to_bfp16ebs8") {
        return false;
    }
    let total = m_pad * (k_pad / 8);
    let grid_x = total.div_ceil(256) as u32;
    let ins = [x.handle.clone()];
    if let Some(aux) = xdna_aux_stream(rt.api) {
        let _guard = aux.lock.lock().unwrap_or_else(|e| e.into_inner());
        let (tx, rx) = std::sync::mpsc::sync_channel::<bool>(1);
        let aux_stream = aux.stream as usize;
        let ready_ev = aux.ready_ev as usize;
        let queued = unsafe {
            enqueue_noscratch(dev, &ins, &[], false, move |stream, reads, _| {
                let Some(record) = rt.api.hip_event_record else {
                    let _ = tx.send(false);
                    return Err(hiprtc_err("hipEventRecord missing"));
                };
                let Some(wait_ev) = rt.api.hip_stream_wait_event else {
                    let _ = tx.send(false);
                    return Err(hiprtc_err("hipStreamWaitEvent missing"));
                };
                let ev = ready_ev as HipEvent;
                let astream = aux_stream as HipStream;
                if record(ev, stream) != HIP_SUCCESS || wait_ev(astream, ev, 0) != HIP_SUCCESS {
                    let _ = tx.send(false);
                    return Err(hiprtc_err("XDNA aux stream event handoff failed"));
                }
                let mut p_x = reads[0];
                let mut p_dst = dst_dev_addr as HipDevicePtr;
                let mut p_m = m as c_int;
                let mut p_k = k as c_int;
                let mut p_mp = m_pad as c_int;
                let mut p_kp = k_pad as c_int;
                let mut p_stats = outlier_stats_dev_addr as HipDevicePtr;
                let mut p_row_off = row_offset_u32 as c_uint;
                let mut params: [*mut c_void; 8] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_dst as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                    (&mut p_mp as *mut c_int).cast(),
                    (&mut p_kp as *mut c_int).cast(),
                    (&mut p_stats as *mut HipDevicePtr).cast(),
                    (&mut p_row_off as *mut c_uint).cast(),
                ];
                let ok = rt
                    .launch_on_stream(
                        astream,
                        "dubu_xdna_pack_x_f32_to_bfp16ebs8",
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        &mut params,
                    )
                    .is_ok();
                let _ = tx.send(ok);
                if ok {
                    Ok(())
                } else {
                    Err(hiprtc_err(
                        "dubu_xdna_pack_x_f32_to_bfp16ebs8 launch failed",
                    ))
                }
            })
        };
        if queued && rx.recv().unwrap_or(false) {
            return unsafe { rt.sync_stream_fast(aux.stream) }.is_ok();
        }
        return false;
    }
    unsafe {
        enqueue_noscratch(dev, &ins, &[], false, move |stream, reads, _| {
            let mut p_x = reads[0];
            let mut p_dst = dst_dev_addr as HipDevicePtr;
            let mut p_m = m as c_int;
            let mut p_k = k as c_int;
            let mut p_mp = m_pad as c_int;
            let mut p_kp = k_pad as c_int;
            let mut p_stats = outlier_stats_dev_addr as HipDevicePtr;
            let mut p_row_off = row_offset_u32 as c_uint;
            let mut params: [*mut c_void; 8] = [
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_dst as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
                (&mut p_mp as *mut c_int).cast(),
                (&mut p_kp as *mut c_int).cast(),
                (&mut p_stats as *mut HipDevicePtr).cast(),
                (&mut p_row_off as *mut c_uint).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "dubu_xdna_pack_x_f32_to_bfp16ebs8",
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("dubu_xdna_pack_x_f32_to_bfp16ebs8 launch failed"))?;
            rt.sync_stream_fast(stream)
                .map_err(|()| hiprtc_err("dubu_xdna_pack_x_f32_to_bfp16ebs8 sync failed"))
        })
    }
}

/// Launch GPU-side `bf16 -> f32` unpacking directly from a HIP-mapped XDNA 2 output BO into `out`.
/// Synchronizes the active HIP stream before returning `true`.
pub fn try_xdna_unpack_y_bf16_to_f32(
    dev: &Device,
    src_dev_addr: usize,
    out: &GpuBuffer,
    m: usize,
    n: usize,
    n_pad: usize,
) -> bool {
    try_xdna_unpack_y_bf16_to_f32_offset(dev, src_dev_addr, out, m, n, n_pad, 0)
}

/// Launch GPU-side `bf16 -> f32` unpacking from a HIP-mapped XDNA 2 output BO or coherent pinned
/// staging buffer into row slice `out[row_offset..row_offset+m, :]`.
/// Synchronizes the active HIP stream before returning `true`.
pub fn try_xdna_unpack_y_bf16_to_f32_offset(
    dev: &Device,
    src_dev_addr: usize,
    out: &GpuBuffer,
    m: usize,
    n: usize,
    n_pad: usize,
    row_offset: usize,
) -> bool {
    if src_dev_addr == 0 || m == 0 || n == 0 {
        return false;
    }
    let Ok(row_offset_u32) = u32::try_from(row_offset) else {
        return false;
    };
    let Some(rt) = runtime() else {
        return false;
    };
    if !rt.has_fn("dubu_xdna_unpack_y_bf16_to_f32") {
        return false;
    }
    let total = m * n;
    let grid_x = total.div_ceil(256) as u32;
    let outs = [out.handle.clone()];
    if let Some(aux) = xdna_aux_stream(rt.api) {
        let _guard = aux.lock.lock().unwrap_or_else(|e| e.into_inner());
        let (tx, rx) = std::sync::mpsc::sync_channel::<bool>(1);
        let aux_stream = aux.stream as usize;
        let ready_ev = aux.ready_ev as usize;
        let queued = unsafe {
            enqueue_noscratch(dev, &[], &outs, false, move |stream, _, writes| {
                let Some(record) = rt.api.hip_event_record else {
                    let _ = tx.send(false);
                    return Err(hiprtc_err("hipEventRecord missing"));
                };
                let Some(wait_ev) = rt.api.hip_stream_wait_event else {
                    let _ = tx.send(false);
                    return Err(hiprtc_err("hipStreamWaitEvent missing"));
                };
                let ev = ready_ev as HipEvent;
                let astream = aux_stream as HipStream;
                if record(ev, stream) != HIP_SUCCESS || wait_ev(astream, ev, 0) != HIP_SUCCESS {
                    let _ = tx.send(false);
                    return Err(hiprtc_err("XDNA aux stream event handoff failed"));
                }
                let mut p_src = src_dev_addr as HipDevicePtr;
                let mut p_out = writes[0];
                let mut p_m = m as c_int;
                let mut p_n = n as c_int;
                let mut p_np = n_pad as c_int;
                let mut p_row_off = row_offset_u32 as c_uint;
                let mut params: [*mut c_void; 6] = [
                    (&mut p_src as *mut HipDevicePtr).cast(),
                    (&mut p_out as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_np as *mut c_int).cast(),
                    (&mut p_row_off as *mut c_uint).cast(),
                ];
                let ok = rt
                    .launch_on_stream(
                        astream,
                        "dubu_xdna_unpack_y_bf16_to_f32",
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        &mut params,
                    )
                    .is_ok();
                let _ = tx.send(ok);
                if ok {
                    Ok(())
                } else {
                    Err(hiprtc_err("dubu_xdna_unpack_y_bf16_to_f32 launch failed"))
                }
            })
        };
        if queued && rx.recv().unwrap_or(false) {
            return unsafe { rt.sync_stream_fast(aux.stream) }.is_ok();
        }
        return false;
    }
    unsafe {
        enqueue_noscratch(dev, &[], &outs, false, move |stream, _, writes| {
            let mut p_src = src_dev_addr as HipDevicePtr;
            let mut p_out = writes[0];
            let mut p_m = m as c_int;
            let mut p_n = n as c_int;
            let mut p_np = n_pad as c_int;
            let mut p_row_off = row_offset_u32 as c_uint;
            let mut params: [*mut c_void; 6] = [
                (&mut p_src as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_np as *mut c_int).cast(),
                (&mut p_row_off as *mut c_uint).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "dubu_xdna_unpack_y_bf16_to_f32",
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("dubu_xdna_unpack_y_bf16_to_f32 launch failed"))?;
            rt.sync_stream_fast(stream)
                .map_err(|()| hiprtc_err("dubu_xdna_unpack_y_bf16_to_f32 sync failed"))
        })
    }
}
