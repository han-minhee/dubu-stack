//! HIPRTC module initialization, stream enqueue helpers, and host/device copies.

use super::arch::{HipArchCapabilities, is_rdna_wmma_kernel_name};
use super::cache::load_or_compile_hsaco;
use super::doorbell::{DoorbellHost, UmaDoorbell};
use super::ffi::{
    HIP_ERROR_NOT_READY, HIP_EVENT_DISABLE_TIMING, HIP_HOST_REGISTER_MAPPED,
    HIP_MEMCPY_DEVICE_TO_HOST, HIP_MEMCPY_HOST_TO_DEVICE, HIP_SUCCESS, HipApi, HipDevicePtr,
    HipEvent, HipFunction, HipModule, HipStream,
};
use super::{ffi, kernels};
use crate::kernels::backend::{Device, GpuBuffer};
use cubecl::hip::compute::HipServer;
use cubecl::server::{Handle, ServerError};
use std::collections::HashMap;
use std::ffi::{CString, c_int, c_uint, c_void};
use std::sync::atomic::{AtomicU32, AtomicU64};
use std::sync::{Mutex, OnceLock};

pub struct HiprtcRuntime {
    pub api: &'static HipApi,
    pub(super) _module: HipModule,
    pub(super) funcs: HashMap<&'static str, HipFunction>,
    pub(super) sync_event: Mutex<Option<HipEvent>>,
    pub doorbell: Option<UmaDoorbell>,
    pub caps: HipArchCapabilities,
    pub(super) is_gfx11: bool,
    pub(super) is_gfx12: bool,
    pub(super) is_cdna: bool,
}

// SAFETY: `HiprtcRuntime` fields are immutable after init except `sync_event` which is behind a `Mutex`.
unsafe impl Send for HiprtcRuntime {}
unsafe impl Sync for HiprtcRuntime {}

impl HiprtcRuntime {
    fn init(strict: bool) -> Result<Self, String> {
        let api = ffi::get_api().ok_or_else(|| "hiprtc disabled or unavailable".to_owned())?;
        let arch = ffi::detect_gfx_arch()
            .ok_or_else(|| "could not detect AMD gfx_target_version for hiprtc".to_owned())?;
        let caps = HipArchCapabilities::from_gfx_arch(&arch).ok_or_else(|| {
            format!("hiprtc targets RDNA gfx11*/gfx12* or CDNA gfx94*/gfx95*, got {arch}")
        })?;
        let is_gfx11 = caps.is_gfx11;
        let is_gfx12_wmma = caps.is_gfx12_wmma;
        let is_cdna = caps.is_cdna();
        let (module, _cache_stats) =
            load_or_compile_hsaco(api, &arch, strict, kernels::HIPRTC_KERNEL_SRC)?;

        let has_rdna_wmma = is_gfx11 || is_gfx12_wmma;
        let names: &[&'static str] = if is_cdna {
            super::kernel_names::CDNA_KERNEL_NAMES
        } else if strict {
            super::kernel_names::STRICT_KERNEL_NAMES
        } else {
            super::kernel_names::RDNA_KERNEL_NAMES
        };
        let mut funcs = HashMap::with_capacity(names.len());
        for &name in names {
            if !is_cdna && !has_rdna_wmma && is_rdna_wmma_kernel_name(name) {
                continue;
            }
            let cname = CString::new(name).map_err(|e| e.to_string())?;
            let mut f: HipFunction = std::ptr::null_mut();
            let frc = unsafe { (api.hip_module_get_function)(&mut f, module, cname.as_ptr()) };
            if frc != HIP_SUCCESS || f.is_null() {
                return Err(format!("hipModuleGetFunction({name}) failed ({frc})"));
            }
            funcs.insert(name, f);
        }
        let sync_event = api.hip_event_create_with_flags.and_then(|create| {
            let mut ev: HipEvent = std::ptr::null_mut();
            let rc = unsafe { create(&mut ev, HIP_EVENT_DISABLE_TIMING) };
            if rc == HIP_SUCCESS && !ev.is_null() {
                Some(ev)
            } else {
                None
            }
        });
        tracing::info!("hiprtc initialized for {arch} ({} kernels)", funcs.len());
        let doorbell = if std::env::var_os("DUBU_DEV_NO_UMA_DOORBELL").is_none()
            && funcs.contains_key("pack_f32_to_bf16_u32_fast_doorbell")
            && let (Some(reg), Some(get_dptr)) =
                (api.hip_host_register, api.hip_host_get_device_pointer)
        {
            let host_ptr = Box::into_raw(Box::new(DoorbellHost {
                done: 0,
                _pad: 0,
                seq: AtomicU64::new(0),
                out_fmt: AtomicU32::new(0),
                out_bytes: AtomicU32::new(0),
                _pad2: 0,
                wg_err: [0.0; 64],
                wg_x: [0.0; 64],
                _rest: [0; 444],
            }));
            let rc = unsafe { reg(host_ptr.cast::<c_void>(), 4096, HIP_HOST_REGISTER_MAPPED) };
            if rc == HIP_SUCCESS {
                let mut dev_ptr: HipDevicePtr = std::ptr::null_mut();
                let grc = unsafe { get_dptr(&mut dev_ptr, host_ptr.cast::<c_void>(), 0) };
                if grc == HIP_SUCCESS && !dev_ptr.is_null() {
                    Some(UmaDoorbell {
                        host_ptr,
                        dev_ptr,
                        state: Mutex::new((0, 0)),
                    })
                } else {
                    if let Some(unreg) = api.hip_host_unregister {
                        let _ = unsafe { unreg(host_ptr.cast::<c_void>()) };
                    }
                    unsafe { drop(Box::from_raw(host_ptr)) };
                    None
                }
            } else {
                unsafe { drop(Box::from_raw(host_ptr)) };
                None
            }
        } else {
            None
        };
        Ok(Self {
            api,
            _module: module,
            funcs,
            sync_event: Mutex::new(sync_event),
            doorbell,
            caps,
            is_gfx11,
            is_gfx12: is_gfx12_wmma,
            is_cdna,
        })
    }

    #[inline]
    pub(super) fn has_wmma(&self) -> bool {
        self.is_gfx11 || self.is_gfx12
    }

    #[inline]
    pub(super) fn has_wmma_i8(&self) -> bool {
        self.is_gfx11 || self.is_gfx12
    }

    #[inline]
    pub(super) fn has_mfma(&self) -> bool {
        self.is_cdna
    }

    pub unsafe fn sync_stream_fast(&self, stream: HipStream) -> Result<(), ()> {
        if let (Some(record), Some(query), Some(ev_sync)) = (
            self.api.hip_event_record,
            self.api.hip_event_query,
            self.api.hip_event_synchronize,
        ) {
            let ev_guard = self.sync_event.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ev) = *ev_guard {
                let rrc = unsafe { record(ev, stream) };
                if rrc == HIP_SUCCESS {
                    let t0 = std::time::Instant::now();
                    let spin_budget = std::time::Duration::from_millis(50);
                    let mut spins = 0u32;
                    loop {
                        let qrc = unsafe { query(ev) };
                        if qrc == HIP_SUCCESS {
                            return Ok(());
                        }
                        if qrc != HIP_ERROR_NOT_READY {
                            break;
                        }
                        spins = spins.wrapping_add(1);
                        if (spins & 63) == 0 && t0.elapsed() >= spin_budget {
                            return if unsafe { ev_sync(ev) } == HIP_SUCCESS {
                                Ok(())
                            } else {
                                Err(())
                            };
                        }
                        std::hint::spin_loop();
                    }
                }
            }
        }
        if unsafe { (self.api.hip_stream_synchronize)(stream) } == HIP_SUCCESS {
            Ok(())
        } else {
            Err(())
        }
    }

    pub fn has_fn(&self, name: &str) -> bool {
        self.funcs.contains_key(name)
    }

    /// Pack `n_pairs` f32->bf16 pairs into UMA-mapped `send_dptr` and wait for GPU completion
    /// using the coherent UMA doorbell when available (5s hard fallback to `sync_stream_fast`).
    pub unsafe fn launch_on_stream(
        &self,
        stream: HipStream,
        name: &'static str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
    ) -> Result<(), ()> {
        let &func = self.funcs.get(name).ok_or(())?;
        let rc = unsafe {
            (self.api.hip_module_launch_kernel)(
                func,
                grid.0 as c_uint,
                grid.1 as c_uint,
                grid.2 as c_uint,
                block.0 as c_uint,
                block.1 as c_uint,
                block.2 as c_uint,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != HIP_SUCCESS {
            tracing::warn!("hipModuleLaunchKernel({name}) failed ({rc})");
            return Err(());
        }
        Ok(())
    }
}

#[inline]
pub fn hiprtc_err(reason: &'static str) -> ServerError {
    ServerError::Generic {
        reason: reason.into(),
        backtrace: Default::default(),
    }
}

pub fn runtime() -> Option<&'static HiprtcRuntime> {
    static RT: OnceLock<Option<HiprtcRuntime>> = OnceLock::new();
    if crate::kernels::tunables::hiprtc_disabled() {
        return None;
    }
    RT.get_or_init(|| match HiprtcRuntime::init(false) {
        Ok(rt) => Some(rt),
        Err(err) => {
            tracing::warn!("hiprtc init skipped: {err}");
            eprintln!("dubu: hiprtc init skipped: {err}");
            None
        }
    })
    .as_ref()
}

/// Strict-IEEE HIPRTC module (`-O3`, no `-ffast-math`) for the Qwen4 super-tile MoE
/// kernels so `exp`/`fdiv`/FMA contraction match CubeCL's generated kernels.
pub(super) fn runtime_strict() -> Option<&'static HiprtcRuntime> {
    static RT: OnceLock<Option<HiprtcRuntime>> = OnceLock::new();
    if crate::kernels::tunables::hiprtc_disabled() {
        return None;
    }
    RT.get_or_init(|| match HiprtcRuntime::init(true) {
        Ok(rt) => Some(rt),
        Err(err) => {
            tracing::warn!("hiprtc strict init skipped: {err}");
            eprintln!("dubu: hiprtc strict init skipped: {err}");
            None
        }
    })
    .as_ref()
}

// During CubeCL's `graph_prepare()` planning runs (`in_capture_window && !capturing`), we still
// register all buffer bindings with CubeCL so memory stays pinned, but discard the live GPU launch
// just like CubeCL's own kernels (preventing state/scratch corruption before `start_capture()`).
// SAFETY: launch may only enqueue work on the supplied stream within declared buffers.
pub unsafe fn enqueue_noscratch<const N: usize, const M: usize>(
    dev: &Device,
    inputs: &[Handle; N],
    outputs: &[Handle; M],
    allow_capture: bool,
    launch: impl FnOnce(HipStream, [HipDevicePtr; N], [HipDevicePtr; M]) -> Result<(), ServerError>
    + Send
    + 'static,
) -> bool {
    let in_capture_window = dev.is_capturing();
    unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            inputs,
            outputs,
            move |stream, reads, writes, capturing| {
                if (capturing || in_capture_window) && !allow_capture {
                    return Err(hiprtc_err("HIPRTC op disallowed during graph capture"));
                }
                if in_capture_window && !capturing {
                    return Ok(());
                }
                let ins = std::array::from_fn(|i| reads[i].ptr.cast::<c_void>());
                let outs = std::array::from_fn(|i| writes[i].ptr.cast::<c_void>());
                if ins.iter().any(|p| p.is_null()) || outs.iter().any(|p| p.is_null()) {
                    return Err(hiprtc_err("HIPRTC received a null device pointer"));
                }
                launch(stream.cast(), ins, outs)
            },
        )
    }
    .is_ok()
}

// Dynamic-arity variant of `enqueue_noscratch` for multi-slot pointer-table kernels (`B <= 64`).
// SAFETY: launch may only enqueue work on the supplied stream within declared buffers.
pub unsafe fn enqueue_noscratch_dyn(
    dev: &Device,
    inputs: &[Handle],
    outputs: &[Handle],
    allow_capture: bool,
    launch: impl FnOnce(HipStream, &[HipDevicePtr], &[HipDevicePtr]) -> Result<(), ServerError>
    + Send
    + 'static,
) -> bool {
    let in_capture_window = dev.is_capturing();
    unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            inputs,
            outputs,
            move |stream, reads, writes, capturing| {
                if (capturing || in_capture_window) && !allow_capture {
                    return Err(hiprtc_err("HIPRTC op disallowed during graph capture"));
                }
                if in_capture_window && !capturing {
                    return Ok(());
                }
                let ins: Vec<HipDevicePtr> = reads.iter().map(|r| r.ptr.cast::<c_void>()).collect();
                let outs: Vec<HipDevicePtr> =
                    writes.iter().map(|w| w.ptr.cast::<c_void>()).collect();
                if ins.iter().any(|p| p.is_null()) || outs.iter().any(|p| p.is_null()) {
                    return Err(hiprtc_err("HIPRTC received a null device pointer"));
                }
                launch(stream.cast(), &ins, &outs)
            },
        )
    }
    .is_ok()
}

#[inline]
pub(super) fn sync_cubecl(dev: &Device) -> bool {
    cubecl::future::block_on(dev.client.sync()).is_ok()
}

pub(super) fn get_ptr(dev: &Device, handle: Handle) -> Option<(impl Sized, HipDevicePtr, u64)> {
    let res = dev.client.get_resource::<HipServer>(handle).ok()?;
    let (ptr, size) = {
        let r = res.resource();
        (r.ptr, r.size)
    };
    if ptr.is_null() {
        return None;
    }
    Some((res, ptr, size))
}

// Keep the fork-specific callback here. The caller uses the submission result
// to select a fallback. A future external_op port must check the written handles.
// SAFETY: launch may only enqueue work on the supplied stream, must stay within
// the declared buffers, and must not retain pointers after submission.
pub(super) unsafe fn enqueue<const N: usize>(
    dev: &Device,
    inputs: &[Handle; N],
    output: &GpuBuffer,
    scratch_bytes: usize,
    launch: impl FnOnce(
        HipStream,
        [HipDevicePtr; N],
        HipDevicePtr,
        HipDevicePtr,
    ) -> Result<(), ServerError>
    + Send
    + 'static,
) -> bool {
    if scratch_bytes == 0 {
        return false;
    }
    // The host mutex serializes submissions only. Let CubeCL track scratch
    // alongside the output until the queued work on this stream has retired.
    let writes = [
        output.handle.clone(),
        dev.hiprtc_scratch_handle(scratch_bytes),
    ];
    unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            inputs,
            &writes,
            move |stream, reads, writes, capturing| {
                if capturing {
                    return Err(hiprtc_err("HIPRTC cannot run during graph capture"));
                }
                let inputs = std::array::from_fn(|i| reads[i].ptr.cast::<c_void>());
                let out = writes[0].ptr.cast::<c_void>();
                let scratch = writes[1].ptr.cast::<c_void>();
                if inputs.iter().any(|p| p.is_null()) || out.is_null() || scratch.is_null() {
                    return Err(hiprtc_err("HIPRTC received a null device pointer"));
                }
                launch(stream.cast(), inputs, out, scratch)
            },
        )
    }
    .is_ok()
}

pub(super) fn conversion_layout(batch: usize, cols: usize) -> Option<(usize, usize)> {
    let elements = batch.checked_mul(cols)?;
    Some((elements, elements.checked_mul(2)?))
}

pub(super) unsafe fn convert_x(
    rt: &HiprtcRuntime,
    stream: HipStream,
    kernel_name: &'static str,
    x_ptr: HipDevicePtr,
    x16_ptr: HipDevicePtr,
    total_elems: usize,
    scale: f32,
) -> Result<HipDevicePtr, ()> {
    let n_vec4 = u32::try_from(total_elems / 4).map_err(|_| ())?;
    let mut p_src = x_ptr;
    let mut p_dst = x16_ptr;
    let mut p_n = n_vec4;
    let mut p_scale = scale;
    let mut params: [*mut c_void; 4] = [
        (&mut p_src as *mut HipDevicePtr).cast(),
        (&mut p_dst as *mut HipDevicePtr).cast(),
        (&mut p_n as *mut u32).cast(),
        (&mut p_scale as *mut f32).cast(),
    ];
    let grid_x = n_vec4.div_ceil(256).max(1);
    unsafe {
        rt.launch_on_stream(
            stream,
            kernel_name,
            (grid_x, 1, 1),
            (256, 1, 1),
            &mut params,
        )?
    };
    Ok(x16_ptr)
}

#[inline]
pub(super) fn grid_128x128(batch: usize, rows: usize) -> u32 {
    (batch.div_ceil(128) * rows.div_ceil(128)) as u32
}

#[inline]
pub(super) fn grid_128x64(batch: usize, rows: usize) -> u32 {
    (batch.div_ceil(128) * rows.div_ceil(64)) as u32
}

#[inline]
pub(super) fn grid_64x128(batch: usize, rows: usize) -> u32 {
    (batch.div_ceil(64) * rows.div_ceil(128)) as u32
}

#[inline]
pub(super) fn grid_64x64(batch: usize, rows: usize) -> u32 {
    (batch.div_ceil(64) * rows.div_ceil(64)) as u32
}

#[inline]
pub fn hiprtc_gemm_enabled() -> bool {
    std::env::var_os("DUBU_DEV_NO_HIPRTC_GEMM").is_none()
}

/// Zero-allocation synchronous device-to-host memcpy via `libamdhip64` (bypasses CubeCL `Vec` alloc).
pub fn try_read_bytes_into_slice(dev: &Device, buf: &GpuBuffer, dst: &mut [u8]) -> bool {
    if !super::arch::can_use_hiprtc(dev) || dst.is_empty() {
        return false;
    }
    let Some(api) = ffi::get_api() else {
        return false;
    };
    if !sync_cubecl(dev) {
        return false;
    }
    let Some((_res, ptr, size)) = get_ptr(dev, buf.handle.clone()) else {
        return false;
    };
    if dst.len() as u64 > size {
        return false;
    }
    let rc = unsafe {
        (api.hip_memcpy)(
            dst.as_mut_ptr().cast::<c_void>(),
            ptr,
            dst.len(),
            HIP_MEMCPY_DEVICE_TO_HOST,
        )
    };
    rc == HIP_SUCCESS
}

/// Zero-allocation synchronous host-to-device memcpy via `libamdhip64` without re-syncing CubeCL.
/// Caller must ensure no pending GPU kernels read or write `buf`.
pub fn try_write_bytes_from_slice_nosync(dev: &Device, buf: &GpuBuffer, src: &[u8]) -> bool {
    if !super::arch::can_use_hiprtc(dev) || src.is_empty() {
        return false;
    }
    let Some(api) = ffi::get_api() else {
        return false;
    };
    let Some((_res, ptr, size)) = get_ptr(dev, buf.handle.clone()) else {
        return false;
    };
    if src.len() as u64 > size {
        return false;
    }
    let rc = unsafe {
        (api.hip_memcpy)(
            ptr,
            src.as_ptr().cast::<c_void>(),
            src.len(),
            HIP_MEMCPY_HOST_TO_DEVICE,
        )
    };
    rc == HIP_SUCCESS
}

/// Zero-allocation synchronous host-to-device memcpy via `libamdhip64` (bypasses CubeCL `Vec` alloc).
pub fn try_write_bytes_from_slice(dev: &Device, buf: &GpuBuffer, src: &[u8]) -> bool {
    if !super::arch::can_use_hiprtc(dev) || src.is_empty() {
        return false;
    }
    if !sync_cubecl(dev) {
        return false;
    }
    try_write_bytes_from_slice_nosync(dev, buf, src)
}
