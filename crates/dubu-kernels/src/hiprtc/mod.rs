pub mod ffi;
pub mod kernels;

use crate::backend::{Device, GpuBuffer};
use cubecl::hip::compute::HipServer;
use cubecl::server::{Handle, ServerError};
use std::collections::HashMap;
use std::ffi::{CString, c_int, c_uint, c_void};
use std::sync::{Mutex, OnceLock};

use ffi::{
    HIP_MEMCPY_DEVICE_TO_HOST, HIP_MEMCPY_HOST_TO_DEVICE, HIP_SUCCESS, HipApi, HipDevicePtr,
    HipFunction, HipModule, HipStream,
};

struct HiprtcRuntime {
    api: &'static HipApi,
    _module: HipModule,
    funcs: HashMap<&'static str, HipFunction>,
    x_scratch: HipDevicePtr,
    x_scratch_bytes: usize,
    attn_scratch: HipDevicePtr,
    attn_scratch_bytes: usize,
}

// SAFETY: Access to `HiprtcRuntime` is serialized behind a global `Mutex`.
unsafe impl Send for HiprtcRuntime {}

impl HiprtcRuntime {
    fn init() -> Result<Self, String> {
        let api = ffi::get_api().ok_or_else(|| "hiprtc disabled or unavailable".to_owned())?;
        let arch = ffi::detect_gfx_arch()
            .ok_or_else(|| "could not detect AMD gfx_target_version for hiprtc".to_owned())?;
        if !(arch.starts_with("gfx11") || arch.starts_with("gfx12")) {
            return Err(format!("hiprtc WMMA targets gfx11*/gfx12*, got {arch}"));
        }
        let hsaco = api.compile_hsaco(kernels::HIPRTC_KERNEL_SRC, "dubu_hiprtc.cpp", &arch)?;
        let mut module: HipModule = std::ptr::null_mut();
        let rc =
            unsafe { (api.hip_module_load_data)(&mut module, hsaco.as_ptr().cast::<c_void>()) };
        if rc != HIP_SUCCESS || module.is_null() {
            return Err(format!("hipModuleLoadData failed ({rc})"));
        }

        let names = [
            "cvt_f32_to_f16_vec4",
            "cvt_f32_to_bf16_vec4",
            "gemm_f16_128x128_bk64",
            "gemm_bf16_128x128_bk64",
            "gemm_q8_0_soa_128x128_bk64",
            "gemm_q4k_direct_128x128_bk64",
            "gemm_q4k_direct_gate_up_swiglu_128x64_bk64",
            "gemm_q6k_soa_128x128_bk64",
            "gemm_q6k_soa_gate_up_swiglu_128x64_bk64",
            "pack_qk_wmma_f16_d64",
            "pack_qk_wmma_f16_d128",
            "pack_vt_wmma_f16_d64",
            "pack_vt_wmma_f16_d128",
            "bidirectional_flash_attn_wmma_d64",
            "bidirectional_flash_attn_wmma_d128",
        ];
        let mut funcs = HashMap::with_capacity(names.len());
        for &name in &names {
            let cname = CString::new(name).map_err(|e| e.to_string())?;
            let mut f: HipFunction = std::ptr::null_mut();
            let frc = unsafe { (api.hip_module_get_function)(&mut f, module, cname.as_ptr()) };
            if frc != HIP_SUCCESS || f.is_null() {
                return Err(format!("hipModuleGetFunction({name}) failed ({frc})"));
            }
            funcs.insert(name, f);
        }
        tracing::info!("hiprtc initialized for {arch} ({} kernels)", funcs.len());
        Ok(Self {
            api,
            _module: module,
            funcs,
            x_scratch: std::ptr::null_mut(),
            x_scratch_bytes: 0,
            attn_scratch: std::ptr::null_mut(),
            attn_scratch_bytes: 0,
        })
    }

    fn ensure_attn_scratch(&mut self, stream: HipStream, bytes: usize) -> Result<HipDevicePtr, ()> {
        if self.attn_scratch_bytes >= bytes && !self.attn_scratch.is_null() {
            return Ok(self.attn_scratch);
        }
        let new_bytes = bytes.next_multiple_of(1024 * 1024).max(bytes);
        let mut new_ptr: HipDevicePtr = std::ptr::null_mut();
        let rc = unsafe { (self.api.hip_malloc)(&mut new_ptr, new_bytes) };
        if rc != HIP_SUCCESS || new_ptr.is_null() {
            tracing::warn!("hiprtc attn hipMalloc({new_bytes}) failed ({rc})");
            return Err(());
        }
        if !self.attn_scratch.is_null() {
            // Drain any earlier work on the active stream before freeing scratch.
            unsafe {
                let _ = (self.api.hip_stream_synchronize)(stream);
                let _ = (self.api.hip_free)(self.attn_scratch);
            }
        }
        self.attn_scratch = new_ptr;
        self.attn_scratch_bytes = new_bytes;
        Ok(new_ptr)
    }

    fn ensure_x_scratch(&mut self, stream: HipStream, bytes: usize) -> Result<HipDevicePtr, ()> {
        if self.x_scratch_bytes >= bytes && !self.x_scratch.is_null() {
            return Ok(self.x_scratch);
        }
        let new_bytes = bytes.next_multiple_of(1024 * 1024).max(bytes);
        let mut new_ptr: HipDevicePtr = std::ptr::null_mut();
        let rc = unsafe { (self.api.hip_malloc)(&mut new_ptr, new_bytes) };
        if rc != HIP_SUCCESS || new_ptr.is_null() {
            tracing::warn!("hiprtc hipMalloc({new_bytes}) failed ({rc})");
            return Err(());
        }
        if !self.x_scratch.is_null() {
            // Drain any earlier work on the active stream before freeing scratch.
            unsafe {
                let _ = (self.api.hip_stream_synchronize)(stream);
                let _ = (self.api.hip_free)(self.x_scratch);
            }
        }
        self.x_scratch = new_ptr;
        self.x_scratch_bytes = new_bytes;
        Ok(new_ptr)
    }

    unsafe fn launch_on_stream(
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
fn hiprtc_err(reason: &'static str) -> ServerError {
    ServerError::Generic {
        reason: reason.into(),
        backtrace: Default::default(),
    }
}

fn runtime() -> Option<&'static Mutex<HiprtcRuntime>> {
    static RT: OnceLock<Option<Mutex<HiprtcRuntime>>> = OnceLock::new();
    if std::env::var_os("DUBU_NO_HIPRTC").is_some_and(|v| v != "0") {
        return None;
    }
    RT.get_or_init(|| match HiprtcRuntime::init() {
        Ok(rt) => Some(Mutex::new(rt)),
        Err(err) => {
            tracing::warn!("hiprtc init skipped: {err}");
            eprintln!("dubu: hiprtc init skipped: {err}");
            None
        }
    })
    .as_ref()
}

#[inline]
fn can_use_hiprtc(dev: &Device) -> bool {
    dev.profile.backend_name == "rocm-hip"
        && matches!(dev.profile.family, dubu_core::TargetFamily::AmdRdnaUma)
        && !dev.is_capturing()
}

#[inline]
fn sync_cubecl(dev: &Device) -> bool {
    cubecl::future::block_on(dev.client.sync()).is_ok()
}

fn get_ptr(dev: &Device, handle: Handle) -> Option<(impl Sized, HipDevicePtr, u64)> {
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

unsafe fn convert_x(
    rt: &mut HiprtcRuntime,
    stream: HipStream,
    kernel_name: &'static str,
    x_ptr: HipDevicePtr,
    batch: usize,
    cols: usize,
    scale: f32,
) -> Result<HipDevicePtr, ()> {
    let total_elems = batch.checked_mul(cols).ok_or(())?;
    let x16_bytes = total_elems.checked_mul(2).ok_or(())?;
    let x16_ptr = rt.ensure_x_scratch(stream, x16_bytes)?;
    let n_vec4 = (total_elems / 4) as u32;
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
fn grid_128x128(batch: usize, rows: usize) -> u32 {
    (batch.div_ceil(128) * rows.div_ceil(128)) as u32
}

#[inline]
fn grid_128x64(batch: usize, rows: usize) -> u32 {
    (batch.div_ceil(128) * rows.div_ceil(64)) as u32
}

pub fn try_gemm_bf16_packed(
    dev: &Device,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc(dev) || batch < 32 || rows < 32 || !cols.is_multiple_of(64) {
        return false;
    }
    let Some(rt_mu) = runtime() else { return false };
    let inputs = [x.handle.clone(), w_packed.handle.clone()];
    let outputs = [out.handle.clone()];
    let ok = unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            &inputs,
            &outputs,
            move |raw_stream, in_res, out_res, _capturing| {
                let x_ptr = in_res[0].ptr.cast::<c_void>();
                let w_ptr = in_res[1].ptr.cast::<c_void>();
                let y_ptr = out_res[0].ptr.cast::<c_void>();
                if x_ptr.is_null() || w_ptr.is_null() || y_ptr.is_null() {
                    return Err(hiprtc_err("hiprtc bf16 gemm received null device pointer"));
                }
                let stream = raw_stream.cast::<c_void>();
                let mut rt = rt_mu.lock().unwrap_or_else(|e| e.into_inner());
                let x_bf16 = convert_x(
                    &mut rt,
                    stream,
                    "cvt_f32_to_bf16_vec4",
                    x_ptr,
                    batch,
                    cols,
                    1.0f32,
                )
                .map_err(|()| hiprtc_err("hiprtc cvt_f32_to_bf16_vec4 failed"))?;
                let mut p_x = x_bf16;
                let mut p_w = w_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut p_inv = 1.0f32;
                let mut params: [*mut c_void; 7] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_w as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                    (&mut p_inv as *mut f32).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_bf16_128x128_bk64",
                    (grid_128x128(batch, rows), 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_bf16_128x128_bk64 failed"))
            },
        )
    }
    .is_ok();
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

pub fn try_gemm_f16_packed(
    dev: &Device,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc(dev) || batch < 32 || rows < 32 || !cols.is_multiple_of(64) {
        return false;
    }
    let Some(rt_mu) = runtime() else { return false };
    let inputs = [x.handle.clone(), w_packed.handle.clone()];
    let outputs = [out.handle.clone()];
    let ok = unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            &inputs,
            &outputs,
            move |raw_stream, in_res, out_res, _capturing| {
                let x_ptr = in_res[0].ptr.cast::<c_void>();
                let w_ptr = in_res[1].ptr.cast::<c_void>();
                let y_ptr = out_res[0].ptr.cast::<c_void>();
                if x_ptr.is_null() || w_ptr.is_null() || y_ptr.is_null() {
                    return Err(hiprtc_err("hiprtc f16 gemm received null device pointer"));
                }
                let stream = raw_stream.cast::<c_void>();
                let mut rt = rt_mu.lock().unwrap_or_else(|e| e.into_inner());
                let x_f16 = convert_x(
                    &mut rt,
                    stream,
                    "cvt_f32_to_f16_vec4",
                    x_ptr,
                    batch,
                    cols,
                    1.0f32,
                )
                .map_err(|()| hiprtc_err("hiprtc cvt_f32_to_f16_vec4 failed"))?;
                let mut p_x = x_f16;
                let mut p_w = w_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut p_inv = 1.0f32;
                let mut params: [*mut c_void; 7] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_w as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                    (&mut p_inv as *mut f32).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_f16_128x128_bk64",
                    (grid_128x128(batch, rows), 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_f16_128x128_bk64 failed"))
            },
        )
    }
    .is_ok();
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q8_0_soa(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) -> bool {
    if !can_use_hiprtc(dev)
        || batch < 32
        || rows < 32
        || !cols.is_multiple_of(64)
        || !qs_row_stride_u32.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt_mu) = runtime() else { return false };
    let (x_scale, inv_x_scale) = if cols > 16384 {
        (1.0f32 / 32.0f32, 32.0f32)
    } else {
        (1.0f32, 1.0f32)
    };
    let inputs = [x.handle.clone(), qs.handle.clone(), scales.handle.clone()];
    let outputs = [out.handle.clone()];
    let ok = unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            &inputs,
            &outputs,
            move |raw_stream, in_res, out_res, _capturing| {
                let x_ptr = in_res[0].ptr.cast::<c_void>();
                let qs_ptr = in_res[1].ptr.cast::<c_void>();
                let sc_ptr = in_res[2].ptr.cast::<c_void>();
                let y_ptr = out_res[0].ptr.cast::<c_void>();
                if x_ptr.is_null() || qs_ptr.is_null() || sc_ptr.is_null() || y_ptr.is_null() {
                    return Err(hiprtc_err("hiprtc q8_0 gemm received null device pointer"));
                }
                let stream = raw_stream.cast::<c_void>();
                let mut rt = rt_mu.lock().unwrap_or_else(|e| e.into_inner());
                let x_f16 = convert_x(
                    &mut rt,
                    stream,
                    "cvt_f32_to_f16_vec4",
                    x_ptr,
                    batch,
                    cols,
                    x_scale,
                )
                .map_err(|()| hiprtc_err("hiprtc cvt_f32_to_f16_vec4 failed"))?;
                let mut p_x = x_f16;
                let mut p_qs = qs_ptr;
                let mut p_sc = sc_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut p_qst = qs_row_stride_u32 as c_int;
                let mut p_spr = (scales_per_row_u32 * 2) as c_int;
                let mut p_inv = inv_x_scale;
                let mut params: [*mut c_void; 10] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_qs as *mut HipDevicePtr).cast(),
                    (&mut p_sc as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                    (&mut p_qst as *mut c_int).cast(),
                    (&mut p_spr as *mut c_int).cast(),
                    (&mut p_inv as *mut f32).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q8_0_soa_128x128_bk64",
                    (grid_128x128(batch, rows), 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_soa_128x128_bk64 failed"))
            },
        )
    }
    .is_ok();
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

pub fn try_gemm_q4k_direct(
    dev: &Device,
    raw_u32: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc(dev) || batch < 32 || rows < 32 || !cols.is_multiple_of(256) {
        return false;
    }
    let Some(rt_mu) = runtime() else { return false };
    let inputs = [x.handle.clone(), raw_u32.handle.clone()];
    let outputs = [out.handle.clone()];
    let ok = unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            &inputs,
            &outputs,
            move |raw_stream, in_res, out_res, _capturing| {
                let x_ptr = in_res[0].ptr.cast::<c_void>();
                let w_ptr = in_res[1].ptr.cast::<c_void>();
                let y_ptr = out_res[0].ptr.cast::<c_void>();
                if x_ptr.is_null() || w_ptr.is_null() || y_ptr.is_null() {
                    return Err(hiprtc_err("hiprtc q4k gemm received null device pointer"));
                }
                let stream = raw_stream.cast::<c_void>();
                let mut rt = rt_mu.lock().unwrap_or_else(|e| e.into_inner());
                let x_f16 = convert_x(
                    &mut rt,
                    stream,
                    "cvt_f32_to_f16_vec4",
                    x_ptr,
                    batch,
                    cols,
                    1.0f32,
                )
                .map_err(|()| hiprtc_err("hiprtc cvt_f32_to_f16_vec4 failed"))?;
                let mut p_x = x_f16;
                let mut p_w = w_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut params: [*mut c_void; 6] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_w as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q4k_direct_128x128_bk64",
                    (grid_128x128(batch, rows), 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_q4k_direct_128x128_bk64 failed"))
            },
        )
    }
    .is_ok();
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

pub fn try_gemm_q4k_direct_gate_up_swiglu(
    dev: &Device,
    g_raw: &GpuBuffer,
    u_raw: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc(dev) || batch < 32 || rows < 32 || !cols.is_multiple_of(256) {
        return false;
    }
    let Some(rt_mu) = runtime() else { return false };
    let inputs = [x.handle.clone(), g_raw.handle.clone(), u_raw.handle.clone()];
    let outputs = [out.handle.clone()];
    let ok = unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            &inputs,
            &outputs,
            move |raw_stream, in_res, out_res, _capturing| {
                let x_ptr = in_res[0].ptr.cast::<c_void>();
                let g_ptr = in_res[1].ptr.cast::<c_void>();
                let u_ptr = in_res[2].ptr.cast::<c_void>();
                let y_ptr = out_res[0].ptr.cast::<c_void>();
                if x_ptr.is_null() || g_ptr.is_null() || u_ptr.is_null() || y_ptr.is_null() {
                    return Err(hiprtc_err(
                        "hiprtc q4k gate+up swiglu received null device pointer",
                    ));
                }
                let stream = raw_stream.cast::<c_void>();
                let mut rt = rt_mu.lock().unwrap_or_else(|e| e.into_inner());
                let x_f16 = convert_x(
                    &mut rt,
                    stream,
                    "cvt_f32_to_f16_vec4",
                    x_ptr,
                    batch,
                    cols,
                    1.0f32,
                )
                .map_err(|()| hiprtc_err("hiprtc cvt_f32_to_f16_vec4 failed"))?;
                let mut p_x = x_f16;
                let mut p_g = g_ptr;
                let mut p_u = u_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut params: [*mut c_void; 7] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_g as *mut HipDevicePtr).cast(),
                    (&mut p_u as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q4k_direct_gate_up_swiglu_128x64_bk64",
                    (grid_128x64(batch, rows), 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| {
                    hiprtc_err("hiprtc gemm_q4k_direct_gate_up_swiglu_128x64_bk64 failed")
                })
            },
        )
    }
    .is_ok();
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q6k_soa(
    dev: &Device,
    ql: &GpuBuffer,
    qh: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc(dev) || batch < 32 || rows < 32 || !cols.is_multiple_of(256) {
        return false;
    }
    let Some(rt_mu) = runtime() else { return false };
    let inputs = [
        x.handle.clone(),
        ql.handle.clone(),
        qh.handle.clone(),
        scales.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let ok = unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            &inputs,
            &outputs,
            move |raw_stream, in_res, out_res, _capturing| {
                let x_ptr = in_res[0].ptr.cast::<c_void>();
                let ql_ptr = in_res[1].ptr.cast::<c_void>();
                let qh_ptr = in_res[2].ptr.cast::<c_void>();
                let sc_ptr = in_res[3].ptr.cast::<c_void>();
                let y_ptr = out_res[0].ptr.cast::<c_void>();
                if x_ptr.is_null()
                    || ql_ptr.is_null()
                    || qh_ptr.is_null()
                    || sc_ptr.is_null()
                    || y_ptr.is_null()
                {
                    return Err(hiprtc_err("hiprtc q6k gemm received null device pointer"));
                }
                let stream = raw_stream.cast::<c_void>();
                let mut rt = rt_mu.lock().unwrap_or_else(|e| e.into_inner());
                let x_f16 = convert_x(
                    &mut rt,
                    stream,
                    "cvt_f32_to_f16_vec4",
                    x_ptr,
                    batch,
                    cols,
                    1.0f32,
                )
                .map_err(|()| hiprtc_err("hiprtc cvt_f32_to_f16_vec4 failed"))?;
                let mut p_x = x_f16;
                let mut p_ql = ql_ptr;
                let mut p_qh = qh_ptr;
                let mut p_sc = sc_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut params: [*mut c_void; 8] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_ql as *mut HipDevicePtr).cast(),
                    (&mut p_qh as *mut HipDevicePtr).cast(),
                    (&mut p_sc as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q6k_soa_128x128_bk64",
                    (grid_128x128(batch, rows), 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_q6k_soa_128x128_bk64 failed"))
            },
        )
    }
    .is_ok();
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q6k_soa_gate_up_swiglu(
    dev: &Device,
    g_ql: &GpuBuffer,
    g_qh: &GpuBuffer,
    g_sc: &GpuBuffer,
    u_ql: &GpuBuffer,
    u_qh: &GpuBuffer,
    u_sc: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc(dev) || batch < 32 || rows < 32 || !cols.is_multiple_of(256) {
        return false;
    }
    let Some(rt_mu) = runtime() else { return false };
    let inputs = [
        x.handle.clone(),
        g_ql.handle.clone(),
        g_qh.handle.clone(),
        g_sc.handle.clone(),
        u_ql.handle.clone(),
        u_qh.handle.clone(),
        u_sc.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let ok = unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            &inputs,
            &outputs,
            move |raw_stream, in_res, out_res, _capturing| {
                let x_ptr = in_res[0].ptr.cast::<c_void>();
                let gql_ptr = in_res[1].ptr.cast::<c_void>();
                let gqh_ptr = in_res[2].ptr.cast::<c_void>();
                let gsc_ptr = in_res[3].ptr.cast::<c_void>();
                let uql_ptr = in_res[4].ptr.cast::<c_void>();
                let uqh_ptr = in_res[5].ptr.cast::<c_void>();
                let usc_ptr = in_res[6].ptr.cast::<c_void>();
                let y_ptr = out_res[0].ptr.cast::<c_void>();
                if x_ptr.is_null()
                    || gql_ptr.is_null()
                    || gqh_ptr.is_null()
                    || gsc_ptr.is_null()
                    || uql_ptr.is_null()
                    || uqh_ptr.is_null()
                    || usc_ptr.is_null()
                    || y_ptr.is_null()
                {
                    return Err(hiprtc_err(
                        "hiprtc q6k gate+up swiglu received null device pointer",
                    ));
                }
                let stream = raw_stream.cast::<c_void>();
                let mut rt = rt_mu.lock().unwrap_or_else(|e| e.into_inner());
                let x_f16 = convert_x(
                    &mut rt,
                    stream,
                    "cvt_f32_to_f16_vec4",
                    x_ptr,
                    batch,
                    cols,
                    1.0f32,
                )
                .map_err(|()| hiprtc_err("hiprtc cvt_f32_to_f16_vec4 failed"))?;
                let mut p_x = x_f16;
                let mut p_gql = gql_ptr;
                let mut p_gqh = gqh_ptr;
                let mut p_gsc = gsc_ptr;
                let mut p_uql = uql_ptr;
                let mut p_uqh = uqh_ptr;
                let mut p_usc = usc_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut params: [*mut c_void; 11] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_gql as *mut HipDevicePtr).cast(),
                    (&mut p_gqh as *mut HipDevicePtr).cast(),
                    (&mut p_gsc as *mut HipDevicePtr).cast(),
                    (&mut p_uql as *mut HipDevicePtr).cast(),
                    (&mut p_uqh as *mut HipDevicePtr).cast(),
                    (&mut p_usc as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q6k_soa_gate_up_swiglu_128x64_bk64",
                    (grid_128x64(batch, rows), 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_q6k_soa_gate_up_swiglu_128x64_bk64 failed"))
            },
        )
    }
    .is_ok();
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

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
    let Some(rt_mu) = runtime() else { return false };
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
    let nq_pad = m_q.div_ceil(16) * 16;
    let nk_pad = m_kv.div_ceil(64) * 64;
    let q_bytes = (n_heads * nq_pad * head_dim * 2).next_multiple_of(256);
    let kv_bytes = (n_kv_heads * nk_pad * head_dim * 2).next_multiple_of(256);
    let total_bytes = q_bytes + kv_bytes * 2;
    let inputs = [q.handle.clone(), k.handle.clone(), v.handle.clone()];
    let outputs = [out.handle.clone()];
    let ok = unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            &inputs,
            &outputs,
            move |raw_stream, in_res, out_res, _capturing| {
                let q_ptr = in_res[0].ptr.cast::<c_void>();
                let k_ptr = in_res[1].ptr.cast::<c_void>();
                let v_ptr = in_res[2].ptr.cast::<c_void>();
                let o_ptr = out_res[0].ptr.cast::<c_void>();
                if q_ptr.is_null() || k_ptr.is_null() || v_ptr.is_null() || o_ptr.is_null() {
                    return Err(hiprtc_err("hiprtc bidir attn received null device pointer"));
                }
                let stream = raw_stream.cast::<c_void>();
                let mut rt = rt_mu.lock().unwrap_or_else(|e| e.into_inner());
                let base_ptr = rt
                    .ensure_attn_scratch(stream, total_bytes)
                    .map_err(|()| hiprtc_err("hiprtc attn scratch allocation failed"))?;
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
    }
    .is_ok();
    if ok {
        dev.record_launch();
        dev.record_launch();
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// Zero-allocation synchronous device-to-host memcpy via `libamdhip64` (bypasses CubeCL `Vec` alloc).
pub fn try_read_bytes_into_slice(dev: &Device, buf: &GpuBuffer, dst: &mut [u8]) -> bool {
    if !can_use_hiprtc(dev) || dst.is_empty() {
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
    if !can_use_hiprtc(dev) || src.is_empty() {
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
    if !can_use_hiprtc(dev) || src.is_empty() {
        return false;
    }
    if !sync_cubecl(dev) {
        return false;
    }
    try_write_bytes_from_slice_nosync(dev, buf, src)
}
