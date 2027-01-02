mod exec;
mod gemm_impl;

pub use exec::IntelOpenVinoNpuExecutor;

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, OnceLock};

use super::{INTEL_STATIC_TILE_LARGE, IntelOpenVinoDeviceInfo, plan_intel_kn_tiles};
use crate::npu::error::{NpuError, Result};
use dubu_core::core::f16_bits_to_f32;

const OV_STATUS_OK: c_int = 0;
const OV_ELEMENT_F16: c_int = 3;
const OV_ELEMENT_I8: c_int = 7;

const INTEL_MATMUL_BUCKETS: &[usize] = &[32, 64, 128, 256];

/// Direct graph dispatch is only used when the planner resolves a single exact static slice
/// (2048/4096 in default auto mode, or the legacy <=5376 exact shape behind `legacy5376`).
#[inline]
fn can_run_direct(k: usize, n: usize) -> bool {
    plan_intel_kn_tiles(k, n).is_identity_single()
}

/// Accumulate a deterministic f32 tile into `acc` in fixed row/column order.
#[inline]
fn accumulate_f16_tile_into_f32(
    y_tile: &[u16],
    y_stride: usize,
    acc: &mut [f32],
    acc_stride: usize,
    row0: usize,
    col0: usize,
    rows: usize,
    cols: usize,
) {
    for r in 0..rows {
        let src = &y_tile[r * y_stride..r * y_stride + cols];
        let dst = &mut acc[(row0 + r) * acc_stride + col0..(row0 + r) * acc_stride + col0 + cols];
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += f16_bits_to_f32(s);
        }
    }
}

#[allow(dead_code)]
const _: () = assert!(INTEL_STATIC_TILE_LARGE <= 4096);

#[inline]
fn current_power_profile_id() -> u8 {
    match crate::npu::backend::active_npu_power_profile() {
        dubu_core::core::NpuPowerProfile::Eco => 0,
        dubu_core::core::NpuPowerProfile::MaxEfficiency => 1,
        dubu_core::core::NpuPowerProfile::Balanced => 2,
        dubu_core::core::NpuPowerProfile::MaxPerf => 3,
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct OvShape {
    rank: i64,
    dims: *mut i64,
}

#[repr(C)]
struct OvAvailableDevices {
    devices: *mut *mut c_char,
    size: usize,
}

#[repr(C)]
struct OvProperty {
    key: *const c_char,
    value: *const c_char,
}

type OvCoreCreateFn = unsafe extern "C" fn(core: *mut *mut c_void) -> c_int;
type OvCoreFreeFn = unsafe extern "C" fn(core: *mut c_void);
type OvCoreGetAvailableDevicesFn =
    unsafe extern "C" fn(core: *const c_void, devices: *mut OvAvailableDevices) -> c_int;
type OvAvailableDevicesFreeFn = unsafe extern "C" fn(devices: *mut OvAvailableDevices);
type OvCoreGetPropertyFn = unsafe extern "C" fn(
    core: *const c_void,
    device_name: *const c_char,
    property_key: *const c_char,
    property_value: *mut *mut c_char,
) -> c_int;
type OvFreeFn = unsafe extern "C" fn(content: *const c_char);
type OvGetErrorInfoFn = unsafe extern "C" fn(status: c_int) -> *const c_char;
type OvGetLastErrMsgFn = unsafe extern "C" fn() -> *const c_char;
type OvCoreReadModelFromMemoryBufferFn = unsafe extern "C" fn(
    core: *const c_void,
    model_str: *const c_char,
    str_len: usize,
    weights: *const c_void,
    model: *mut *mut c_void,
) -> c_int;
type OvModelFreeFn = unsafe extern "C" fn(model: *mut c_void);
type OvCoreCompileModelZeroPropsFn = unsafe extern "C" fn(
    core: *const c_void,
    model: *const c_void,
    device_name: *const c_char,
    property_args_size: usize,
    compiled_model: *mut *mut c_void,
) -> c_int;
type OvCoreCompileModelPropsFn = unsafe extern "C" fn(
    core: *const c_void,
    model: *const c_void,
    device_name: *const c_char,
    num_properties: usize,
    properties: *const OvProperty,
    compiled_model: *mut *mut c_void,
) -> c_int;
type OvCompiledModelExportFn =
    unsafe extern "C" fn(compiled_model: *const c_void, export_model_path: *const c_char) -> c_int;
type OvCoreImportModelFn = unsafe extern "C" fn(
    core: *const c_void,
    content: *const c_char,
    content_size: usize,
    device_name: *const c_char,
    compiled_model: *mut *mut c_void,
) -> c_int;
type OvCompiledModelFreeFn = unsafe extern "C" fn(compiled_model: *mut c_void);
type OvCompiledModelCreateInferRequestFn =
    unsafe extern "C" fn(compiled_model: *const c_void, infer_request: *mut *mut c_void) -> c_int;
type OvInferRequestFreeFn = unsafe extern "C" fn(infer_request: *mut c_void);
type OvInferRequestSetInputTensorByIndexFn =
    unsafe extern "C" fn(infer_request: *mut c_void, idx: usize, tensor: *const c_void) -> c_int;
type OvInferRequestSetOutputTensorByIndexFn =
    unsafe extern "C" fn(infer_request: *mut c_void, idx: usize, tensor: *const c_void) -> c_int;
type OvInferRequestGetOutputTensorByIndexFn = unsafe extern "C" fn(
    infer_request: *const c_void,
    idx: usize,
    tensor: *mut *mut c_void,
) -> c_int;
type OvInferRequestInferFn = unsafe extern "C" fn(infer_request: *mut c_void) -> c_int;
type OvTensorCreateFromHostPtrFn = unsafe extern "C" fn(
    elem_type: c_int,
    shape: OvShape,
    host_ptr: *mut c_void,
    tensor: *mut *mut c_void,
) -> c_int;
type OvTensorDataFn = unsafe extern "C" fn(tensor: *const c_void, data: *mut *mut c_void) -> c_int;
type OvTensorFreeFn = unsafe extern "C" fn(tensor: *mut c_void);

#[cfg(target_os = "windows")]
struct DynLib {
    dll: crate::npu::win_dll::WinDll,
    _dep_dlls: Vec<crate::npu::win_dll::WinDll>,
}

#[cfg(target_os = "windows")]
impl DynLib {
    fn open(path: &Path) -> Result<Self> {
        let norm_path = super::discovery::normalize_win_path(path);
        // Preload sibling Intel TBB (`tbb12.dll`) and core `openvino.dll` when loading from
        // an extracted OpenVINO toolkit tree without requiring PATH edits.
        let mut dep_dlls = Vec::new();
        if let Some(bin_dir) = norm_path.parent() {
            let mut tbb_candidates = vec![bin_dir.join("tbb12.dll")];
            if let Some(rt_dir) = bin_dir
                .parent()
                .and_then(Path::parent)
                .and_then(Path::parent)
            {
                tbb_candidates.push(rt_dir.join(r"3rdparty\tbb\bin\tbb12.dll"));
            }
            for cand in tbb_candidates {
                if cand.is_file()
                    && let Ok(dep) = crate::npu::win_dll::WinDll::open(&cand, true)
                {
                    dep_dlls.push(dep);
                    break;
                }
            }
            let core_dll = bin_dir.join("openvino.dll");
            if core_dll.is_file()
                && let Ok(dep) = crate::npu::win_dll::WinDll::open(&core_dll, true)
            {
                dep_dlls.push(dep);
            }
        }
        let dll = crate::npu::win_dll::WinDll::open(&norm_path, true).map_err(|code| {
            NpuError::RuntimeLoad(format!(
                "failed to load {} (Win32 error {code})",
                norm_path.display()
            ))
        })?;
        Ok(Self {
            dll,
            _dep_dlls: dep_dlls,
        })
    }

    fn symbol(&self, name: &CStr) -> Option<*mut c_void> {
        self.dll.symbol(name)
    }
}

#[cfg(target_os = "linux")]
struct DynLib {
    handle: *mut c_void,
}

#[cfg(target_os = "linux")]
impl DynLib {
    fn open(path: &Path) -> Result<Self> {
        let cstr = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| NpuError::RuntimeLoad("invalid library path".into()))?;
        // SAFETY: `cstr` is a valid NUL-terminated path/soname.
        let handle = unsafe { libc::dlopen(cstr.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            let msg = unsafe {
                let err = libc::dlerror();
                if err.is_null() {
                    "dlopen failed".to_owned()
                } else {
                    CStr::from_ptr(err).to_string_lossy().into_owned()
                }
            };
            return Err(NpuError::RuntimeLoad(format!(
                "failed to load {}: {msg}",
                path.display()
            )));
        }
        Ok(Self { handle })
    }

    fn symbol(&self, name: &CStr) -> Option<*mut c_void> {
        // SAFETY: `self.handle` is a valid dlopen handle and `name` is NUL-terminated.
        let sym = unsafe { libc::dlsym(self.handle, name.as_ptr()) };
        (!sym.is_null()).then_some(sym)
    }
}

#[cfg(target_os = "linux")]
impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                libc::dlclose(self.handle);
            }
        }
    }
}

// SAFETY: dynamic library handle and resolved OpenVINO C entrypoints are process-global immutable.
unsafe impl Send for DynLib {}
unsafe impl Sync for DynLib {}

pub(super) struct OvFns {
    _lib: DynLib,
    core_create: OvCoreCreateFn,
    core_free: OvCoreFreeFn,
    get_available_devices: OvCoreGetAvailableDevicesFn,
    available_devices_free: OvAvailableDevicesFreeFn,
    get_property: Option<OvCoreGetPropertyFn>,
    ov_free: Option<OvFreeFn>,
    get_error_info: Option<OvGetErrorInfoFn>,
    get_last_err_msg: Option<OvGetLastErrMsgFn>,
    read_model_from_memory_buffer: OvCoreReadModelFromMemoryBufferFn,
    model_free: OvModelFreeFn,
    compile_model_zero_props: OvCoreCompileModelZeroPropsFn,
    compile_model_props: Option<OvCoreCompileModelPropsFn>,
    export_model: Option<OvCompiledModelExportFn>,
    import_model: Option<OvCoreImportModelFn>,
    compiled_model_free: OvCompiledModelFreeFn,
    create_infer_request: OvCompiledModelCreateInferRequestFn,
    infer_request_free: OvInferRequestFreeFn,
    set_input_tensor_by_index: OvInferRequestSetInputTensorByIndexFn,
    set_output_tensor_by_index: Option<OvInferRequestSetOutputTensorByIndexFn>,
    get_output_tensor_by_index: OvInferRequestGetOutputTensorByIndexFn,
    infer: OvInferRequestInferFn,
    tensor_create_from_host_ptr: OvTensorCreateFromHostPtrFn,
    tensor_data: OvTensorDataFn,
    tensor_free: OvTensorFreeFn,
    has_remote_context_usm: bool,
}

// SAFETY: OpenVINO C API function pointers are process-global immutable entrypoints.
unsafe impl Send for OvFns {}
unsafe impl Sync for OvFns {}

impl OvFns {
    fn load(path: &Path) -> Result<Self> {
        let lib = DynLib::open(path)?;

        unsafe fn req<T: Copy>(lib: &DynLib, name: &CStr) -> Result<T> {
            let p = lib.symbol(name).ok_or_else(|| {
                NpuError::RuntimeLoad(format!(
                    "OpenVINO C symbol {} missing",
                    name.to_string_lossy()
                ))
            })?;
            Ok(unsafe { core::mem::transmute_copy(&p) })
        }

        unsafe fn opt<T: Copy>(lib: &DynLib, name: &CStr) -> Option<T> {
            lib.symbol(name)
                .map(|p| unsafe { core::mem::transmute_copy(&p) })
        }

        unsafe {
            Ok(Self {
                core_create: req(&lib, c"ov_core_create")?,
                core_free: req(&lib, c"ov_core_free")?,
                get_available_devices: req(&lib, c"ov_core_get_available_devices")?,
                available_devices_free: req(&lib, c"ov_available_devices_free")?,
                get_property: opt(&lib, c"ov_core_get_property"),
                ov_free: opt(&lib, c"ov_free"),
                get_error_info: opt(&lib, c"ov_get_error_info"),
                get_last_err_msg: opt(&lib, c"ov_get_last_err_msg"),
                read_model_from_memory_buffer: req(&lib, c"ov_core_read_model_from_memory_buffer")?,
                model_free: req(&lib, c"ov_model_free")?,
                compile_model_zero_props: req(&lib, c"ov_core_compile_model")?,
                compile_model_props: opt(&lib, c"ov_core_compile_model_props"),
                export_model: opt(&lib, c"ov_compiled_model_export_model"),
                import_model: opt(&lib, c"ov_core_import_model"),
                compiled_model_free: req(&lib, c"ov_compiled_model_free")?,
                create_infer_request: req(&lib, c"ov_compiled_model_create_infer_request")?,
                infer_request_free: req(&lib, c"ov_infer_request_free")?,
                set_input_tensor_by_index: req(
                    &lib,
                    c"ov_infer_request_set_input_tensor_by_index",
                )?,
                set_output_tensor_by_index: opt(
                    &lib,
                    c"ov_infer_request_set_output_tensor_by_index",
                ),
                get_output_tensor_by_index: req(
                    &lib,
                    c"ov_infer_request_get_output_tensor_by_index",
                )?,
                infer: req(&lib, c"ov_infer_request_infer")?,
                tensor_create_from_host_ptr: req(&lib, c"ov_tensor_create_from_host_ptr")?,
                tensor_data: req(&lib, c"ov_tensor_data")?,
                tensor_free: req(&lib, c"ov_tensor_free")?,
                has_remote_context_usm: lib.symbol(c"ov_core_create_context").is_some()
                    && lib.symbol(c"ov_remote_context_create_tensor").is_some(),
                _lib: lib,
            })
        }
    }

    fn check(&self, status: c_int, context: &str) -> Result<()> {
        if status == OV_STATUS_OK {
            return Ok(());
        }
        let code_str = self
            .get_error_info
            .and_then(|f| {
                let p = unsafe { f(status) };
                (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
            })
            .unwrap_or_else(|| format!("status={status}"));
        let detail = self
            .get_last_err_msg
            .and_then(|f| {
                let p = unsafe { f() };
                (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
            })
            .unwrap_or_default();
        if detail.is_empty() {
            Err(NpuError::ExecutionFailed(format!("{context}: {code_str}")))
        } else {
            Err(NpuError::ExecutionFailed(format!(
                "{context}: {code_str} ({detail})"
            )))
        }
    }

    fn query_npu_info(&self, core: *mut c_void) -> Option<IntelOpenVinoDeviceInfo> {
        let mut devs = OvAvailableDevices {
            devices: core::ptr::null_mut(),
            size: 0,
        };
        let rc = unsafe { (self.get_available_devices)(core, &raw mut devs) };
        if rc != OV_STATUS_OK {
            return None;
        }
        let mut has_npu = false;
        if !devs.devices.is_null() {
            for i in 0..devs.size {
                let ptr = unsafe { *devs.devices.add(i) };
                if !ptr.is_null() {
                    let name = unsafe { CStr::from_ptr(ptr) }.to_string_lossy();
                    if name == "NPU" || name.starts_with("NPU.") {
                        has_npu = true;
                        break;
                    }
                }
            }
        }
        unsafe { (self.available_devices_free)(&raw mut devs) };
        if !has_npu {
            return None;
        }

        let get_prop = |key: &CStr| -> Option<String> {
            let get_fn = self.get_property?;
            let mut val: *mut c_char = core::ptr::null_mut();
            let rc = unsafe { get_fn(core, c"NPU".as_ptr(), key.as_ptr(), &raw mut val) };
            if rc != OV_STATUS_OK || val.is_null() {
                return None;
            }
            let s = unsafe { CStr::from_ptr(val) }
                .to_string_lossy()
                .trim()
                .to_owned();
            if let Some(free_fn) = self.ov_free {
                unsafe { free_fn(val) };
            }
            (!s.is_empty()).then_some(s)
        };

        let full_device_name =
            get_prop(c"FULL_DEVICE_NAME").unwrap_or_else(|| "Intel NPU".to_owned());
        let driver_version = get_prop(c"NPU_DRIVER_VERSION");
        let total_mem_bytes =
            get_prop(c"NPU_DEVICE_TOTAL_MEM_SIZE").and_then(|s| s.parse::<u64>().ok());

        Some(IntelOpenVinoDeviceInfo {
            full_device_name,
            driver_version,
            total_mem_bytes,
            has_remote_context_usm: self.has_remote_context_usm,
        })
    }
}

pub(super) struct OvCoreHandle {
    core: *mut c_void,
    fns: Arc<OvFns>,
}

unsafe impl Send for OvCoreHandle {}
unsafe impl Sync for OvCoreHandle {}

impl Drop for OvCoreHandle {
    fn drop(&mut self) {
        if !self.core.is_null() {
            unsafe { (self.fns.core_free)(self.core) };
        }
    }
}

struct OvCompiledModelHandle {
    compiled: *mut c_void,
    fns: Arc<OvFns>,
}

unsafe impl Send for OvCompiledModelHandle {}
unsafe impl Sync for OvCompiledModelHandle {}

impl Drop for OvCompiledModelHandle {
    fn drop(&mut self) {
        if !self.compiled.is_null() {
            unsafe { (self.fns.compiled_model_free)(self.compiled) };
        }
    }
}

struct OvInferRequestHandle {
    req: *mut c_void,
    fns: Arc<OvFns>,
}

unsafe impl Send for OvInferRequestHandle {}
unsafe impl Sync for OvInferRequestHandle {}

impl Drop for OvInferRequestHandle {
    fn drop(&mut self) {
        if !self.req.is_null() {
            unsafe { (self.fns.infer_request_free)(self.req) };
        }
    }
}

/// Owns a stable heap-allocated FP16 buffer and its pre-bound `ov_tensor_t`.
/// Field drop order is load-bearing: `tensor` drops (`ov_tensor_free`) BEFORE `backing` frees!
struct BoundF16HostTensor {
    tensor: OvTensorGuard,
    backing: Box<[u16]>,
}

// SAFETY: only accessed under `OvCompiledSession::state` Mutex; `backing` is a heap Box whose
// address stays fixed and outlives `tensor` by Rust declaration-order drop semantics.
unsafe impl Send for BoundF16HostTensor {}

impl BoundF16HostTensor {
    fn new(fns: &Arc<OvFns>, rows: usize, cols: usize) -> Result<Self> {
        let mut backing = vec![0u16; rows * cols].into_boxed_slice();
        let mut dims = [rows as i64, cols as i64];
        let shape = OvShape {
            rank: 2,
            dims: dims.as_mut_ptr(),
        };
        let mut raw: *mut c_void = core::ptr::null_mut();
        let rc = unsafe {
            (fns.tensor_create_from_host_ptr)(
                OV_ELEMENT_F16,
                shape,
                backing.as_mut_ptr().cast::<c_void>(),
                &raw mut raw,
            )
        };
        fns.check(rc, "ov_tensor_create_from_host_ptr(bound)")?;
        if raw.is_null() {
            return Err(NpuError::ExecutionFailed(
                "ov_tensor_create_from_host_ptr returned null".into(),
            ));
        }
        Ok(Self {
            tensor: OvTensorGuard {
                tensor: raw,
                fns: Arc::clone(fns),
            },
            backing,
        })
    }
}

struct SessionHostBuffers {
    x: BoundF16HostTensor,
    w0: BoundF16HostTensor,
    w1: Option<BoundF16HostTensor>,
    y0: Option<BoundF16HostTensor>,
    y1: Option<BoundF16HostTensor>,
}

/// Field order is load-bearing: `infer_req` drops BEFORE `host_bufs` frees bound tensors and backings.
struct OvCompiledSessionState {
    infer_req: OvInferRequestHandle,
    host_bufs: Option<SessionHostBuffers>,
}

/// Cached OpenVINO compiled model + reusable infer request + persistent pre-bound host buffers.
/// Field order is load-bearing: `state` drops BEFORE `_compiled`.
struct OvCompiledSession {
    state: Mutex<OvCompiledSessionState>,
    _compiled: OvCompiledModelHandle,
}

struct OvTensorGuard {
    tensor: *mut c_void,
    fns: Arc<OvFns>,
}

impl Drop for OvTensorGuard {
    fn drop(&mut self) {
        if !self.tensor.is_null() {
            unsafe { (self.fns.tensor_free)(self.tensor) };
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum SessionKind {
    Single,
    Dual,
    Q4A16 { block_size: usize },
    W8A8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SessionKey {
    kind: SessionKind,
    m: usize,
    k: usize,
    n: usize,
    perf_profile: u8,
}

pub(super) static SHARED_OV_FNS: OnceLock<Arc<OvFns>> = OnceLock::new();
pub(super) static SHARED_OV_CORE: OnceLock<Arc<OvCoreHandle>> = OnceLock::new();
pub(super) static SHARED_OV_INFO: OnceLock<IntelOpenVinoDeviceInfo> = OnceLock::new();
pub(super) static EXPORT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

pub(super) fn probe_live_npu_device(lib_path: &Path) -> Option<IntelOpenVinoDeviceInfo> {
    if let Some(info) = SHARED_OV_INFO.get() {
        return Some(info.clone());
    }
    let fns = if let Some(existing) = SHARED_OV_FNS.get() {
        Arc::clone(existing)
    } else {
        Arc::new(OvFns::load(lib_path).ok()?)
    };
    let core_handle = if let Some(existing) = SHARED_OV_CORE.get() {
        Arc::clone(existing)
    } else {
        let mut core: *mut c_void = core::ptr::null_mut();
        if unsafe { (fns.core_create)(&raw mut core) } != OV_STATUS_OK || core.is_null() {
            return None;
        }
        Arc::new(OvCoreHandle {
            core,
            fns: Arc::clone(&fns),
        })
    };
    let info = fns.query_npu_info(core_handle.core)?;
    if SHARED_OV_INFO.set(info.clone()).is_ok() {
        tracing::info!(
            device = %info.full_device_name,
            driver = ?info.driver_version,
            mem_bytes = ?info.total_mem_bytes,
            has_remote_context_usm = info.has_remote_context_usm,
            "probed Intel OpenVINO NPU device"
        );
    }
    let _ = SHARED_OV_FNS.set(fns);
    let _ = SHARED_OV_CORE.set(core_handle);
    Some(info)
}
