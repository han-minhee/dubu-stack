use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

pub type HipError = c_int;
pub type HiprtcResult = c_int;
pub type HipStream = *mut c_void;
pub type HipModule = *mut c_void;
pub type HipFunction = *mut c_void;
pub type HipDevicePtr = *mut c_void;
pub type HipEvent = *mut c_void;
pub type HipExternalMemory = *mut c_void;
pub type HiprtcProgram = *mut c_void;

pub const HIP_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD: c_int = 1;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HipExternalMemoryHandleDesc {
    pub handle_type: c_int,
    pub fd: c_int,
    pub size: u64,
    pub flags: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HipExternalMemoryBufferDesc {
    pub offset: u64,
    pub size: u64,
    pub flags: c_uint,
}

pub const HIP_SUCCESS: HipError = 0;
pub const HIP_ERROR_NOT_READY: HipError = 600;
pub const HIPRTC_SUCCESS: HiprtcResult = 0;
pub const HIP_STREAM_NON_BLOCKING: c_uint = 1;
pub const HIP_HOST_REGISTER_MAPPED: c_uint = 0x02;
pub const HIP_HOST_MALLOC_MAPPED: c_uint = 0x02;
/// `hipHostMallocCoherent` (`0x4000_0000` in ROCm `hip_runtime_api.h`; note `0x04` is
/// `hipHostMallocWriteCombined`, which makes CPU reads uncached).
pub const HIP_HOST_MALLOC_COHERENT: c_uint = 0x4000_0000;
pub const HIP_EVENT_DISABLE_TIMING: c_uint = 0x02;
pub const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

pub struct HipApi {
    _hip_lib: *mut c_void,
    _rtc_lib: *mut c_void,
    pub hiprtc_create_program: unsafe extern "C" fn(
        prog: *mut HiprtcProgram,
        src: *const c_char,
        name: *const c_char,
        num_headers: c_int,
        headers: *const *const c_char,
        include_names: *const *const c_char,
    ) -> HiprtcResult,
    pub hiprtc_compile_program: unsafe extern "C" fn(
        prog: HiprtcProgram,
        num_options: c_int,
        options: *const *const c_char,
    ) -> HiprtcResult,
    pub hiprtc_get_code_size:
        unsafe extern "C" fn(prog: HiprtcProgram, code_size_ret: *mut usize) -> HiprtcResult,
    pub hiprtc_get_code:
        unsafe extern "C" fn(prog: HiprtcProgram, code: *mut c_char) -> HiprtcResult,
    pub hiprtc_get_program_log_size:
        unsafe extern "C" fn(prog: HiprtcProgram, log_size_ret: *mut usize) -> HiprtcResult,
    pub hiprtc_get_program_log:
        unsafe extern "C" fn(prog: HiprtcProgram, log: *mut c_char) -> HiprtcResult,
    pub hiprtc_destroy_program: unsafe extern "C" fn(prog: *mut HiprtcProgram) -> HiprtcResult,
    pub hiprtc_version:
        Option<unsafe extern "C" fn(major: *mut c_int, minor: *mut c_int) -> HiprtcResult>,
    pub hip_module_load_data:
        unsafe extern "C" fn(module: *mut HipModule, image: *const c_void) -> HipError,
    pub hip_module_get_function: unsafe extern "C" fn(
        function: *mut HipFunction,
        module: HipModule,
        kname: *const c_char,
    ) -> HipError,
    pub hip_module_launch_kernel: unsafe extern "C" fn(
        f: HipFunction,
        grid_dim_x: c_uint,
        grid_dim_y: c_uint,
        grid_dim_z: c_uint,
        block_dim_x: c_uint,
        block_dim_y: c_uint,
        block_dim_z: c_uint,
        shared_mem_bytes: c_uint,
        stream: HipStream,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> HipError,
    pub hip_malloc: unsafe extern "C" fn(ptr: *mut *mut c_void, size: usize) -> HipError,
    pub hip_free: unsafe extern "C" fn(ptr: *mut c_void) -> HipError,
    pub hip_memcpy: unsafe extern "C" fn(
        dst: *mut c_void,
        src: *const c_void,
        size_bytes: usize,
        kind: c_int,
    ) -> HipError,
    pub hip_memcpy_async: unsafe extern "C" fn(
        dst: *mut c_void,
        src: *const c_void,
        size_bytes: usize,
        kind: c_int,
        stream: HipStream,
    ) -> HipError,
    pub hip_device_synchronize: unsafe extern "C" fn() -> HipError,
    pub hip_stream_create_with_flags:
        unsafe extern "C" fn(stream: *mut HipStream, flags: c_uint) -> HipError,
    pub hip_stream_create_with_priority: Option<
        unsafe extern "C" fn(stream: *mut HipStream, flags: c_uint, priority: c_int) -> HipError,
    >,
    pub hip_device_get_stream_priority_range: Option<
        unsafe extern "C" fn(least_priority: *mut c_int, greatest_priority: *mut c_int) -> HipError,
    >,
    pub hip_stream_synchronize: unsafe extern "C" fn(stream: HipStream) -> HipError,
    pub hip_stream_wait_event:
        Option<unsafe extern "C" fn(stream: HipStream, event: HipEvent, flags: c_uint) -> HipError>,
    pub hip_host_register:
        Option<unsafe extern "C" fn(host_ptr: *mut c_void, size: usize, flags: c_uint) -> HipError>,
    pub hip_host_unregister: Option<unsafe extern "C" fn(host_ptr: *mut c_void) -> HipError>,
    pub hip_host_get_device_pointer: Option<
        unsafe extern "C" fn(
            dev_ptr: *mut *mut c_void,
            hst_ptr: *mut c_void,
            flags: c_uint,
        ) -> HipError,
    >,
    pub hip_host_malloc:
        Option<unsafe extern "C" fn(ptr: *mut *mut c_void, size: usize, flags: c_uint) -> HipError>,
    pub hip_host_free: Option<unsafe extern "C" fn(ptr: *mut c_void) -> HipError>,
    pub hip_get_error_string: Option<unsafe extern "C" fn(err: HipError) -> *const c_char>,
    pub hip_event_create_with_flags:
        Option<unsafe extern "C" fn(event: *mut HipEvent, flags: c_uint) -> HipError>,
    pub hip_event_destroy: Option<unsafe extern "C" fn(event: HipEvent) -> HipError>,
    pub hip_event_record:
        Option<unsafe extern "C" fn(event: HipEvent, stream: HipStream) -> HipError>,
    pub hip_event_query: Option<unsafe extern "C" fn(event: HipEvent) -> HipError>,
    pub hip_event_synchronize: Option<unsafe extern "C" fn(event: HipEvent) -> HipError>,
    pub hip_import_external_memory: Option<
        unsafe extern "C" fn(
            ext_mem_out: *mut HipExternalMemory,
            mem_handle_desc: *const HipExternalMemoryHandleDesc,
        ) -> HipError,
    >,
    pub hip_external_memory_get_mapped_buffer: Option<
        unsafe extern "C" fn(
            dev_ptr: *mut *mut c_void,
            ext_mem: HipExternalMemory,
            buffer_desc: *const HipExternalMemoryBufferDesc,
        ) -> HipError,
    >,
    pub hip_destroy_external_memory:
        Option<unsafe extern "C" fn(ext_mem: HipExternalMemory) -> HipError>,
}

// SAFETY: Loaded shared library handles and function pointers are process-global and thread-safe.
unsafe impl Send for HipApi {}
unsafe impl Sync for HipApi {}

unsafe fn try_open_any(names: &[&str]) -> *mut c_void {
    for &name in names {
        if let Ok(c) = CString::new(name) {
            let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if !h.is_null() {
                return h;
            }
        }
    }
    std::ptr::null_mut()
}

unsafe fn load_sym<T: Copy>(lib: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).map_err(|e| e.to_string())?;
    let p = unsafe { dlsym(lib, c.as_ptr()) };
    if p.is_null() {
        return Err(format!("missing symbol {name}"));
    }
    // SAFETY: Caller specifies exact C function pointer signature matching `name`.
    Ok(unsafe { std::mem::transmute_copy(&p) })
}

unsafe fn try_load_sym<T: Copy>(lib: *mut c_void, name: &str) -> Option<T> {
    let c = CString::new(name).ok()?;
    let p = unsafe { dlsym(lib, c.as_ptr()) };
    if p.is_null() {
        return None;
    }
    // SAFETY: Caller specifies exact C function pointer signature matching `name`.
    Some(unsafe { std::mem::transmute_copy(&p) })
}

impl HipApi {
    pub fn load() -> Result<Self, String> {
        // SAFETY: Dynamically loads already-installed ROCm runtime libraries without hard linkage.
        unsafe {
            let hip_lib = try_open_any(&[
                "libamdhip64.so.7",
                "libamdhip64.so.6",
                "libamdhip64.so",
                "/opt/rocm/lib/libamdhip64.so.7",
                "/opt/rocm/lib/libamdhip64.so",
            ]);
            if hip_lib.is_null() {
                return Err("unable to dlopen libamdhip64".into());
            }
            let rtc_lib = try_open_any(&[
                "libhiprtc.so.7",
                "libhiprtc.so.6",
                "libhiprtc.so",
                "/opt/rocm/lib/libhiprtc.so.7",
                "/opt/rocm/lib/libhiprtc.so",
            ]);
            if rtc_lib.is_null() {
                return Err("unable to dlopen libhiprtc".into());
            }
            Ok(Self {
                _hip_lib: hip_lib,
                _rtc_lib: rtc_lib,
                hiprtc_create_program: load_sym(rtc_lib, "hiprtcCreateProgram")?,
                hiprtc_compile_program: load_sym(rtc_lib, "hiprtcCompileProgram")?,
                hiprtc_get_code_size: load_sym(rtc_lib, "hiprtcGetCodeSize")?,
                hiprtc_get_code: load_sym(rtc_lib, "hiprtcGetCode")?,
                hiprtc_get_program_log_size: load_sym(rtc_lib, "hiprtcGetProgramLogSize")?,
                hiprtc_get_program_log: load_sym(rtc_lib, "hiprtcGetProgramLog")?,
                hiprtc_destroy_program: load_sym(rtc_lib, "hiprtcDestroyProgram")?,
                hiprtc_version: try_load_sym(rtc_lib, "hiprtcVersion"),
                hip_module_load_data: load_sym(hip_lib, "hipModuleLoadData")?,
                hip_module_get_function: load_sym(hip_lib, "hipModuleGetFunction")?,
                hip_module_launch_kernel: load_sym(hip_lib, "hipModuleLaunchKernel")?,
                hip_malloc: load_sym(hip_lib, "hipMalloc")?,
                hip_free: load_sym(hip_lib, "hipFree")?,
                hip_memcpy: load_sym(hip_lib, "hipMemcpy")?,
                hip_memcpy_async: load_sym(hip_lib, "hipMemcpyAsync")?,
                hip_device_synchronize: load_sym(hip_lib, "hipDeviceSynchronize")?,
                hip_stream_create_with_flags: load_sym(hip_lib, "hipStreamCreateWithFlags")?,
                hip_stream_create_with_priority: try_load_sym(
                    hip_lib,
                    "hipStreamCreateWithPriority",
                ),
                hip_device_get_stream_priority_range: try_load_sym(
                    hip_lib,
                    "hipDeviceGetStreamPriorityRange",
                ),
                hip_stream_synchronize: load_sym(hip_lib, "hipStreamSynchronize")?,
                hip_stream_wait_event: try_load_sym(hip_lib, "hipStreamWaitEvent"),
                hip_host_register: try_load_sym(hip_lib, "hipHostRegister"),
                hip_host_unregister: try_load_sym(hip_lib, "hipHostUnregister"),
                hip_host_get_device_pointer: try_load_sym(hip_lib, "hipHostGetDevicePointer"),
                hip_host_malloc: try_load_sym(hip_lib, "hipHostMalloc"),
                hip_host_free: try_load_sym(hip_lib, "hipHostFree"),
                hip_get_error_string: try_load_sym(hip_lib, "hipGetErrorString"),
                hip_event_create_with_flags: try_load_sym(hip_lib, "hipEventCreateWithFlags"),
                hip_event_destroy: try_load_sym(hip_lib, "hipEventDestroy"),
                hip_event_record: try_load_sym(hip_lib, "hipEventRecord"),
                hip_event_query: try_load_sym(hip_lib, "hipEventQuery"),
                hip_event_synchronize: try_load_sym(hip_lib, "hipEventSynchronize"),
                hip_import_external_memory: try_load_sym(hip_lib, "hipImportExternalMemory"),
                hip_external_memory_get_mapped_buffer: try_load_sym(
                    hip_lib,
                    "hipExternalMemoryGetMappedBuffer",
                ),
                hip_destroy_external_memory: try_load_sym(hip_lib, "hipDestroyExternalMemory"),
            })
        }
    }

    pub fn hip_err_str(&self, err: HipError) -> String {
        if let Some(f) = self.hip_get_error_string {
            let p = unsafe { f(err) };
            if !p.is_null() {
                return unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
            }
        }
        format!("rc={err}")
    }

    pub fn rocm_version(&self) -> String {
        if let Some(ver_fn) = self.hiprtc_version {
            let (mut major, mut minor): (c_int, c_int) = (0, 0);
            if unsafe { ver_fn(&mut major, &mut minor) } == HIPRTC_SUCCESS
                && (major > 0 || minor > 0)
            {
                return format!("{major}.{minor}");
            }
        }
        if let Ok(text) = std::fs::read_to_string("/opt/rocm/.info/version") {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                return trimmed.to_owned();
            }
        }
        "unknown".to_owned()
    }

    pub fn compile_hsaco(&self, src: &str, name: &str, arch: &str) -> Result<Vec<u8>, String> {
        self.compile_hsaco_mode(src, name, arch, true)
    }

    /// Compile with `-O3` only (no `-ffast-math`) so `exp`/`fdiv` match CubeCL's strict
    /// IEEE codegen instead of fast v_exp_f32 / v_rcp_f32 approximations.
    pub fn compile_hsaco_strict(
        &self,
        src: &str,
        name: &str,
        arch: &str,
    ) -> Result<Vec<u8>, String> {
        self.compile_hsaco_mode(src, name, arch, false)
    }

    fn compile_hsaco_mode(
        &self,
        src: &str,
        name: &str,
        arch: &str,
        fast_math: bool,
    ) -> Result<Vec<u8>, String> {
        let c_src = CString::new(src).map_err(|e| e.to_string())?;
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let opt_arch =
            CString::new(format!("--gpu-architecture={arch}")).map_err(|e| e.to_string())?;
        let opt_std = CString::new("-std=c++17").map_err(|e| e.to_string())?;
        let opt_o3 = CString::new("-O3").map_err(|e| e.to_string())?;
        let opt_fm = CString::new("-ffast-math").map_err(|e| e.to_string())?;
        let mut opts_vec: Vec<*const c_char> =
            vec![opt_arch.as_ptr(), opt_std.as_ptr(), opt_o3.as_ptr()];
        if fast_math {
            opts_vec.push(opt_fm.as_ptr());
        }
        let opts = opts_vec;

        let mut prog: HiprtcProgram = std::ptr::null_mut();
        let rc = unsafe {
            (self.hiprtc_create_program)(
                &mut prog,
                c_src.as_ptr(),
                c_name.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            )
        };
        if rc != HIPRTC_SUCCESS {
            return Err(format!("hiprtcCreateProgram failed ({rc})"));
        }

        let compile_rc =
            unsafe { (self.hiprtc_compile_program)(prog, opts.len() as c_int, opts.as_ptr()) };
        if compile_rc != HIPRTC_SUCCESS {
            let mut log_sz: usize = 0;
            let _ = unsafe { (self.hiprtc_get_program_log_size)(prog, &mut log_sz) };
            let mut log_buf = vec![0u8; log_sz.saturating_add(1)];
            if log_sz > 0 {
                let _ = unsafe {
                    (self.hiprtc_get_program_log)(prog, log_buf.as_mut_ptr().cast::<c_char>())
                };
            }
            let log_str = CStr::from_bytes_until_nul(&log_buf)
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|_| String::from_utf8_lossy(&log_buf).into_owned());
            unsafe {
                let _ = (self.hiprtc_destroy_program)(&mut prog);
            }
            return Err(format!(
                "hiprtcCompileProgram({arch}) failed ({compile_rc}):\n{log_str}"
            ));
        }

        let mut code_sz: usize = 0;
        let sz_rc = unsafe { (self.hiprtc_get_code_size)(prog, &mut code_sz) };
        if sz_rc != HIPRTC_SUCCESS || code_sz == 0 {
            unsafe {
                let _ = (self.hiprtc_destroy_program)(&mut prog);
            }
            return Err(format!("hiprtcGetCodeSize failed ({sz_rc})"));
        }
        let mut code = vec![0u8; code_sz];
        let get_rc = unsafe { (self.hiprtc_get_code)(prog, code.as_mut_ptr().cast::<c_char>()) };
        unsafe {
            let _ = (self.hiprtc_destroy_program)(&mut prog);
        }
        if get_rc != HIPRTC_SUCCESS {
            return Err(format!("hiprtcGetCode failed ({get_rc})"));
        }
        Ok(code)
    }
}

pub fn get_api() -> Option<&'static HipApi> {
    static API: OnceLock<Option<HipApi>> = OnceLock::new();
    if crate::kernels::tunables::hiprtc_disabled() {
        return None;
    }
    API.get_or_init(|| match HipApi::load() {
        Ok(api) => Some(api),
        Err(err) => {
            tracing::debug!("hiprtc unavailable: {err}");
            None
        }
    })
    .as_ref()
}

/// ABI-safe GPU architecture detection via `DUBU_DEV_HIPRTC_ARCH` or KFD `gfx_target_version`.
pub fn detect_gfx_arch() -> Option<String> {
    if let Some(v) = crate::kernels::tunables::hiprtc_arch_override() {
        return Some(v);
    }
    let dir = std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes").ok()?;
    for entry in dir.flatten() {
        let prop_path = entry.path().join("properties");
        let Ok(text) = std::fs::read_to_string(prop_path) else {
            continue;
        };
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("gfx_target_version ")
                && let Ok(ver) = rest.trim().parse::<u32>()
            {
                if ver == 0 {
                    continue;
                }
                let major = ver / 10000;
                let minor = (ver / 100) % 100;
                let step = ver % 100;
                if major >= 10 {
                    return Some(format!("gfx{major}{minor}{step}"));
                }
            }
        }
    }
    None
}
