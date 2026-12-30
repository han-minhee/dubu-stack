use std::path::{Path, PathBuf};

use crate::core::f16_bits_to_f32;

use crate::npu::error::{NpuError, Result};

/// Standard static sequence-length buckets for Intel NPU (Level Zero / OpenVINO) graph compilation.
pub const INTEL_NPU_STATIC_BUCKETS: &[usize] = &[1, 32, 64, 128, 256];

/// Required byte alignment for Intel Level Zero USM host/shared buffers (`zeMemAllocHost` / `zeMemAllocShared`).
pub const INTEL_NPU_USM_ALIGN_BYTES: usize = 64;

/// Level Zero graph extension format constants (`ze_graph_format_t`).
pub const ZE_GRAPH_FORMAT_NGRAPH_LITE: u32 = 1;
pub const ZE_GRAPH_FORMAT_NATIVE: u32 = 2;

/// Linux `DRM_IOCTL_BASE` (`'d'`) for `drivers/accel/ivpu` (`intel_vpu`).
pub const IVPU_DRM_IOCTL_BASE: u8 = b'd';

/// Select the smallest static Intel NPU prefill/decode bucket `>= seq_len`.
pub fn select_intel_bucket(seq_len: usize) -> Option<usize> {
    INTEL_NPU_STATIC_BUCKETS
        .iter()
        .copied()
        .find(|&b| b >= seq_len)
}

/// Align byte size up to Intel NPU Level Zero USM 64-byte alignment.
pub fn intel_usm_aligned_bytes(bytes: usize) -> usize {
    let rem = bytes % INTEL_NPU_USM_ALIGN_BYTES;
    if rem == 0 {
        bytes.max(INTEL_NPU_USM_ALIGN_BYTES)
    } else {
        bytes + (INTEL_NPU_USM_ALIGN_BYTES - rem)
    }
}

/// Symmetric INT8 weights + `f16` / `f32` per-block-32 scales formatted for Intel NPU Level Zero / OpenVINO.
#[derive(Debug, Clone, PartialEq)]
pub struct IntelPackedW8 {
    pub rows: usize,
    pub cols: usize,
    pub weights_i8: Vec<i8>,
    pub block_scales_f16: Vec<u16>,
    pub block_scales_f32: Vec<f32>,
}

/// Symmetric INT4 packed nibbles (2 weights per byte, zero-point 0 / signed `-8..=7` via `0..15` bias)
/// + per-block-32 scales formatted for Intel NPU (`I4` weight compression).
#[derive(Debug, Clone, PartialEq)]
pub struct IntelPackedW4 {
    pub rows: usize,
    pub cols: usize,
    pub nibbles_u8: Vec<u8>,
    pub block_scales_f16: Vec<u16>,
    pub block_scales_f32: Vec<f32>,
}

/// Repack DUBU `Q8_0SoA` into contiguous row-major `i8` + block-32 scales for Intel NPU execution.
pub fn pack_q8_0_for_intel_npu(
    qs_u32: &[u32],
    scales_u32: &[u32],
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) -> Result<IntelPackedW8> {
    if !cols.is_multiple_of(32) {
        return Err(NpuError::ShapeMismatch(format!(
            "Intel NPU Q8_0 pack requires cols divisible by 32, got {cols}"
        )));
    }
    let blocks_per_row = cols / 32;
    if qs_row_stride_u32 < blocks_per_row * 8
        || scales_per_row_u32 < blocks_per_row.div_ceil(2)
        || qs_u32.len() < rows * qs_row_stride_u32
        || scales_u32.len() < rows * scales_per_row_u32
    {
        return Err(NpuError::ShapeMismatch(
            "Q8_0SoA buffer smaller than declared matrix dimensions".into(),
        ));
    }

    let mut weights_i8 = Vec::with_capacity(rows * cols);
    let mut block_scales_f16 = Vec::with_capacity(rows * blocks_per_row);
    let mut block_scales_f32 = Vec::with_capacity(rows * blocks_per_row);

    for r in 0..rows {
        let q_row = &qs_u32[r * qs_row_stride_u32..];
        let s_row = &scales_u32[r * scales_per_row_u32..];
        for b in 0..blocks_per_row {
            let sw = s_row[b / 2];
            let s_bits = if b % 2 == 0 {
                (sw & 0xFFFF) as u16
            } else {
                (sw >> 16) as u16
            };
            block_scales_f16.push(s_bits);
            block_scales_f32.push(f16_bits_to_f32(s_bits));
            for w in 0..8 {
                let bytes = q_row[b * 8 + w].to_le_bytes();
                for byte in bytes {
                    weights_i8.push(byte as i8);
                }
            }
        }
    }

    Ok(IntelPackedW8 {
        rows,
        cols,
        weights_i8,
        block_scales_f16,
        block_scales_f32,
    })
}

/// Repack DUBU `Q4_0SoA` split-half nibbles into sequential `(2k, 2k+1)` packed INT4 bytes + block-32
/// scales for Intel NPU (`NPU_COMPILER_TYPE=DRIVER` / OpenVINO `SYM_INT4` group-32).
pub fn pack_q4_0_for_intel_npu(
    qs_u32: &[u32],
    scales_u32: &[u32],
    rows: usize,
    cols: usize,
    scales_per_row_u32: usize,
) -> Result<IntelPackedW4> {
    if !cols.is_multiple_of(32) {
        return Err(NpuError::ShapeMismatch(format!(
            "Intel NPU Q4_0 pack requires cols divisible by 32, got {cols}"
        )));
    }
    let blocks_per_row = cols / 32;
    if scales_per_row_u32 < blocks_per_row.div_ceil(2)
        || qs_u32.len() < rows * blocks_per_row * 4
        || scales_u32.len() < rows * scales_per_row_u32
    {
        return Err(NpuError::ShapeMismatch(
            "Q4_0SoA buffer smaller than declared matrix dimensions".into(),
        ));
    }

    let mut nibbles_u8 = vec![0u8; rows * (cols / 2)];
    let mut block_scales_f16 = Vec::with_capacity(rows * blocks_per_row);
    let mut block_scales_f32 = Vec::with_capacity(rows * blocks_per_row);

    for r in 0..rows {
        let q_row = &qs_u32[r * blocks_per_row * 4..];
        let s_row = &scales_u32[r * scales_per_row_u32..];
        let dst_row = &mut nibbles_u8[r * (cols / 2)..(r + 1) * (cols / 2)];
        for b in 0..blocks_per_row {
            let sw = s_row[b / 2];
            let s_bits = if b % 2 == 0 {
                (sw & 0xFFFF) as u16
            } else {
                (sw >> 16) as u16
            };
            block_scales_f16.push(s_bits);
            block_scales_f32.push(f16_bits_to_f32(s_bits));

            let mut vals = [0u8; 32];
            for w in 0..4 {
                let bytes = q_row[b * 4 + w].to_le_bytes();
                for (j, byte) in bytes.into_iter().enumerate() {
                    let idx = w * 4 + j;
                    vals[idx] = byte & 0x0F;
                    vals[idx + 16] = byte >> 4;
                }
            }
            let dst_blk = &mut dst_row[b * 16..(b + 1) * 16];
            for k in 0..16 {
                dst_blk[k] = (vals[k * 2] & 0x0F) | ((vals[k * 2 + 1] & 0x0F) << 4);
            }
        }
    }

    Ok(IntelPackedW4 {
        rows,
        cols,
        nibbles_u8,
        block_scales_f16,
        block_scales_f32,
    })
}

/// Probed OpenVINO `"NPU"` device properties reported by `openvino_c`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntelOpenVinoDeviceInfo {
    pub full_device_name: String,
    pub driver_version: Option<String>,
    pub total_mem_bytes: Option<u64>,
}

/// Discover a dynamically loadable OpenVINO C runtime (`openvino_c.dll` on Windows,
/// `libopenvino_c.so` on Linux) from standard environment variables and install locations.
pub fn discover_openvino_c_lib() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        discover_openvino_c_lib_windows()
    }
    #[cfg(target_os = "linux")]
    {
        discover_openvino_c_lib_linux()
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        None
    }
}

#[cfg(target_os = "windows")]
fn normalize_win_path(path: &Path) -> PathBuf {
    // `LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR)` rejects forward slashes on Windows.
    PathBuf::from(path.to_string_lossy().replace('/', "\\"))
}

#[cfg(target_os = "windows")]
fn discover_openvino_c_lib_windows() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    for env_key in ["DUBU_OPENVINO_C_DLL", "DUBU_OPENVINO_C_LIB"] {
        if let Ok(val) = std::env::var(env_key)
            && !val.is_empty()
        {
            candidates.push(normalize_win_path(Path::new(&val)));
        }
    }
    for dir in crate::npu::deps::npu_runtime_search_dirs(crate::core::NpuVendor::IntelNpu) {
        let d = normalize_win_path(&dir);
        candidates.push(d.join("openvino_c.dll"));
        candidates.push(d.join(r"runtime\bin\intel64\Release\openvino_c.dll"));
    }
    if let Ok(ov_dir) = std::env::var("OPENVINO_DIR")
        && !ov_dir.is_empty()
    {
        let root = normalize_win_path(Path::new(&ov_dir));
        for sub in [
            r"runtime\bin\intel64\Release\openvino_c.dll",
            r"runtime\bin\intel64\openvino_c.dll",
            r"bin\intel64\Release\openvino_c.dll",
            r"bin\openvino_c.dll",
            "openvino_c.dll",
        ] {
            candidates.push(root.join(sub));
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("openvino_c.dll"));
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let p = dir.join("openvino_c.dll");
            if p.is_file() {
                candidates.push(p);
            }
        }
    }
    for base in [
        PathBuf::from(r"C:\Program Files (x86)\Intel"),
        PathBuf::from(r"C:\Program Files\Intel"),
    ] {
        if let Ok(entries) = std::fs::read_dir(&base) {
            let mut dirs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.is_dir()
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.to_ascii_lowercase().contains("openvino"))
                })
                .collect();
            dirs.sort();
            dirs.reverse();
            for d in dirs {
                candidates.push(d.join(r"runtime\bin\intel64\Release\openvino_c.dll"));
                candidates.push(d.join(r"bin\openvino_c.dll"));
            }
        }
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA")
        && !local.is_empty()
    {
        let local_p = PathBuf::from(&local);
        candidates.push(local_p.join(r"dubu\openvino\runtime\bin\intel64\Release\openvino_c.dll"));
        candidates
            .push(local_p.join(r"Programs\OpenVINO\runtime\bin\intel64\Release\openvino_c.dll"));
        let py_base = local_p.join(r"Programs\Python");
        if let Ok(entries) = std::fs::read_dir(&py_base) {
            for e in entries.filter_map(|e| e.ok()) {
                candidates.push(
                    e.path()
                        .join(r"Lib\site-packages\openvino\libs\openvino_c.dll"),
                );
            }
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

#[cfg(target_os = "linux")]
fn discover_openvino_c_lib_linux() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    for env_key in ["DUBU_OPENVINO_C_LIB", "DUBU_OPENVINO_C_DLL"] {
        if let Ok(val) = std::env::var(env_key)
            && !val.is_empty()
        {
            candidates.push(PathBuf::from(val));
        }
    }
    for dir in crate::npu::deps::npu_runtime_search_dirs(crate::core::NpuVendor::IntelNpu) {
        candidates.push(dir.join("libopenvino_c.so"));
        candidates.push(dir.join("runtime/lib/intel64/libopenvino_c.so"));
    }
    if let Ok(ov_dir) = std::env::var("OPENVINO_DIR")
        && !ov_dir.is_empty()
    {
        let root = PathBuf::from(ov_dir);
        for sub in [
            "runtime/lib/intel64/libopenvino_c.so",
            "lib/intel64/libopenvino_c.so",
            "lib/libopenvino_c.so",
            "libopenvino_c.so",
        ] {
            candidates.push(root.join(sub));
        }
    }
    for sys in [
        "/opt/intel/openvino/runtime/lib/intel64/libopenvino_c.so",
        "/usr/lib/x86_64-linux-gnu/libopenvino_c.so",
        "/usr/lib64/libopenvino_c.so",
        "/usr/local/lib/libopenvino_c.so",
    ] {
        candidates.push(PathBuf::from(sys));
    }
    if let Some(found) = candidates.into_iter().find(|p| p.is_file()) {
        return Some(found);
    }
    // Check default dynamic linker search path for system-installed `libopenvino_c.so`.
    for soname in [
        "libopenvino_c.so",
        "libopenvino_c.so.2026",
        "libopenvino_c.so.2025",
    ] {
        if let Ok(cstr) = std::ffi::CString::new(soname) {
            // SAFETY: `cstr` is a valid NUL-terminated library name.
            let h = unsafe { libc::dlopen(cstr.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
            if !h.is_null() {
                unsafe {
                    libc::dlclose(h);
                }
                return Some(PathBuf::from(soname));
            }
        }
    }
    None
}

/// Probe whether `lib_path` exposes a live OpenVINO `"NPU"` device. Never panics.
pub fn probe_openvino_npu_device(lib_path: &Path) -> Option<IntelOpenVinoDeviceInfo> {
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    {
        openvino_npu::probe_live_npu_device(lib_path)
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        let _ = lib_path;
        None
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
pub use openvino_npu::IntelOpenVinoNpuExecutor;

#[cfg(any(target_os = "windows", target_os = "linux"))]
mod openvino_npu {
    use std::collections::HashMap;
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};

    use rayon::prelude::*;

    use super::{IntelOpenVinoDeviceInfo, discover_openvino_c_lib};
    use crate::core::{DType, f16_bits_to_f32, f32_to_f16_bits};
    use crate::npu::backend::GemmExecutor;
    use crate::npu::cache::{ArtifactCache, ArtifactKey, CompiledArtifact};
    use crate::npu::error::{NpuError, Result};
    use crate::npu::onnx_proto::{build_fp16_dual_matmul_model, build_fp16_matmul_model};

    const OV_STATUS_OK: c_int = 0;
    const OV_ELEMENT_F16: c_int = 3;

    const INTEL_MATMUL_BUCKETS: &[usize] = &[32, 64, 128, 256];
    const INTEL_TILE_DIM: usize = 4096;
    const INTEL_MAX_DIRECT_DIM: usize = 5376;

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
    type OvCompiledModelExportFn = unsafe extern "C" fn(
        compiled_model: *const c_void,
        export_model_path: *const c_char,
    ) -> c_int;
    type OvCoreImportModelFn = unsafe extern "C" fn(
        core: *const c_void,
        content: *const c_char,
        content_size: usize,
        device_name: *const c_char,
        compiled_model: *mut *mut c_void,
    ) -> c_int;
    type OvCompiledModelFreeFn = unsafe extern "C" fn(compiled_model: *mut c_void);
    type OvCompiledModelCreateInferRequestFn = unsafe extern "C" fn(
        compiled_model: *const c_void,
        infer_request: *mut *mut c_void,
    ) -> c_int;
    type OvInferRequestFreeFn = unsafe extern "C" fn(infer_request: *mut c_void);
    type OvInferRequestSetInputTensorByIndexFn = unsafe extern "C" fn(
        infer_request: *mut c_void,
        idx: usize,
        tensor: *const c_void,
    ) -> c_int;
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
    type OvTensorDataFn =
        unsafe extern "C" fn(tensor: *const c_void, data: *mut *mut c_void) -> c_int;
    type OvTensorFreeFn = unsafe extern "C" fn(tensor: *mut c_void);

    #[cfg(target_os = "windows")]
    struct DynLib {
        dll: crate::npu::win_dll::WinDll,
        _dep_dlls: Vec<crate::npu::win_dll::WinDll>,
    }

    #[cfg(target_os = "windows")]
    impl DynLib {
        fn open(path: &Path) -> Result<Self> {
            let norm_path = super::normalize_win_path(path);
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

    struct OvFns {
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
        get_output_tensor_by_index: OvInferRequestGetOutputTensorByIndexFn,
        infer: OvInferRequestInferFn,
        tensor_create_from_host_ptr: OvTensorCreateFromHostPtrFn,
        tensor_data: OvTensorDataFn,
        tensor_free: OvTensorFreeFn,
        #[allow(dead_code)]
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
                    read_model_from_memory_buffer: req(
                        &lib,
                        c"ov_core_read_model_from_memory_buffer",
                    )?,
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
                    (!p.is_null())
                        .then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
                })
                .unwrap_or_else(|| format!("status={status}"));
            let detail = self
                .get_last_err_msg
                .and_then(|f| {
                    let p = unsafe { f() };
                    (!p.is_null())
                        .then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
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
            })
        }
    }

    struct OvCoreHandle {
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

    /// Cached OpenVINO compiled model + reusable infer request for one static `(dual, m, k, n)`.
    /// Field order is load-bearing: `infer_req` drops BEFORE `_compiled`.
    struct OvCompiledSession {
        infer_req: Mutex<OvInferRequestHandle>,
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
    struct SessionKey {
        dual: bool,
        m: usize,
        k: usize,
        n: usize,
    }

    static SHARED_OV_FNS: OnceLock<Arc<OvFns>> = OnceLock::new();
    static SHARED_OV_CORE: OnceLock<Arc<OvCoreHandle>> = OnceLock::new();
    static SHARED_OV_INFO: OnceLock<IntelOpenVinoDeviceInfo> = OnceLock::new();
    static EXPORT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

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
        let _ = SHARED_OV_FNS.set(fns);
        let _ = SHARED_OV_CORE.set(core_handle);
        let _ = SHARED_OV_INFO.set(info.clone());
        Some(info)
    }

    /// Live Intel NPU GEMM executor backed by dynamically loaded OpenVINO C runtime (`openvino_c`).
    ///
    /// Compiles pure-Rust ONNX IR v9 / opset 19 FP16 single and dual MatMul graphs directly onto
    /// OpenVINO `"NPU"` (with `PERFORMANCE_HINT=LATENCY`, `NPU_TURBO=YES`), persists compiled blobs
    /// in [`ArtifactCache`], and tiles large LLM FFN dimensions cleanly onto canonical static shapes.
    ///
    /// Note: Field order is load-bearing — `sessions` MUST drop BEFORE `core`, which drops BEFORE `fns`.
    pub struct IntelOpenVinoNpuExecutor {
        sessions: Mutex<HashMap<SessionKey, Arc<OvCompiledSession>>>,
        core: Arc<OvCoreHandle>,
        fns: Arc<OvFns>,
        device_info: IntelOpenVinoDeviceInfo,
        hw_fingerprint: String,
        cache: ArtifactCache,
    }

    impl IntelOpenVinoNpuExecutor {
        pub fn try_new(
            lib_hint: Option<&Path>,
            hw_fingerprint: Option<String>,
            cache_dir: Option<PathBuf>,
        ) -> Result<Self> {
            let fns = if let Some(existing) = SHARED_OV_FNS.get() {
                Arc::clone(existing)
            } else {
                let lib_path = lib_hint
                    .filter(|p| p.is_file())
                    .map(Path::to_path_buf)
                    .or_else(discover_openvino_c_lib)
                    .ok_or_else(|| {
                        NpuError::RuntimeLoad(
                            "OpenVINO C runtime (openvino_c.dll / libopenvino_c.so) not found; set OPENVINO_DIR"
                                .into(),
                        )
                    })?;
                let loaded = Arc::new(OvFns::load(&lib_path)?);
                let _ = SHARED_OV_FNS.set(Arc::clone(&loaded));
                SHARED_OV_FNS.get().map(Arc::clone).unwrap_or(loaded)
            };

            let core = if let Some(existing) = SHARED_OV_CORE.get() {
                Arc::clone(existing)
            } else {
                let mut raw_core: *mut c_void = core::ptr::null_mut();
                let rc = unsafe { (fns.core_create)(&raw mut raw_core) };
                fns.check(rc, "ov_core_create")?;
                if raw_core.is_null() {
                    return Err(NpuError::RuntimeLoad(
                        "ov_core_create returned null core handle".into(),
                    ));
                }
                let handle = Arc::new(OvCoreHandle {
                    core: raw_core,
                    fns: Arc::clone(&fns),
                });
                let _ = SHARED_OV_CORE.set(Arc::clone(&handle));
                SHARED_OV_CORE.get().map(Arc::clone).unwrap_or(handle)
            };

            let device_info = if let Some(existing) = SHARED_OV_INFO.get() {
                existing.clone()
            } else {
                let probed = fns.query_npu_info(core.core).ok_or_else(|| {
                    NpuError::Unavailable(
                        "OpenVINO runtime loaded, but no live \"NPU\" device is available".into(),
                    )
                })?;
                let _ = SHARED_OV_INFO.set(probed.clone());
                probed
            };

            let resolved_fp = hw_fingerprint.unwrap_or_else(|| {
                format!(
                    "intel-ov-npu-{}-{}",
                    device_info.full_device_name,
                    device_info.driver_version.as_deref().unwrap_or("unknown")
                )
            });
            let resolved_cache_dir = cache_dir.unwrap_or_else(ArtifactCache::default_cache_dir);

            Ok(Self {
                sessions: Mutex::new(HashMap::new()),
                core,
                fns,
                device_info,
                hw_fingerprint: resolved_fp,
                cache: ArtifactCache::new(resolved_cache_dir),
            })
        }

        pub fn device_info(&self) -> &IntelOpenVinoDeviceInfo {
            &self.device_info
        }

        fn select_m_bucket(m: usize) -> usize {
            INTEL_MATMUL_BUCKETS
                .iter()
                .copied()
                .find(|&b| b >= m)
                .unwrap_or(256)
        }

        fn artifact_key(&self, key: SessionKey) -> ArtifactKey {
            let tag = if key.dual { "dual" } else { "mm" };
            ArtifactKey {
                model_sha256: format!("intel_ov_{tag}_m{}_k{}_n{}", key.m, key.k, key.n),
                hw_fingerprint: self.hw_fingerprint.clone(),
                shape_bucket: format!("m{}_k{}_n{}", key.m, key.k, key.n),
                quant_tag: "f16".to_owned(),
            }
        }

        fn try_import_cached(&self, art_key: &ArtifactKey) -> Option<OvCompiledModelHandle> {
            let import_fn = self.fns.import_model?;
            let artifact = self.cache.get(art_key).ok()??;
            if artifact.payload.is_empty() {
                return None;
            }
            let mut compiled: *mut c_void = core::ptr::null_mut();
            let rc = unsafe {
                import_fn(
                    self.core.core,
                    artifact.payload.as_ptr().cast::<c_char>(),
                    artifact.payload.len(),
                    c"NPU".as_ptr(),
                    &raw mut compiled,
                )
            };
            if rc == OV_STATUS_OK && !compiled.is_null() {
                Some(OvCompiledModelHandle {
                    compiled,
                    fns: Arc::clone(&self.fns),
                })
            } else {
                None
            }
        }

        fn try_export_to_cache(&self, compiled: *mut c_void, art_key: &ArtifactKey) {
            let Some(export_fn) = self.fns.export_model else {
                return;
            };
            let seq = EXPORT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_path = std::env::temp_dir().join(format!(
                "dubu_ov_npu_{}_{}.blob",
                std::process::id(),
                seq
            ));
            let Ok(tmp_c) = CString::new(tmp_path.to_string_lossy().as_bytes()) else {
                return;
            };
            let rc = unsafe { export_fn(compiled, tmp_c.as_ptr()) };
            if rc == OV_STATUS_OK
                && let Ok(payload) = std::fs::read(&tmp_path)
                && !payload.is_empty()
            {
                let _ = self.cache.put(&CompiledArtifact {
                    key: art_key.clone(),
                    payload,
                });
            }
            let _ = std::fs::remove_file(&tmp_path);
        }

        fn compile_graph(&self, key: SessionKey) -> Result<OvCompiledModelHandle> {
            let art_key = self.artifact_key(key);
            if let Some(imported) = self.try_import_cached(&art_key) {
                return Ok(imported);
            }

            let model_bytes = if key.dual {
                build_fp16_dual_matmul_model(key.m, key.k, key.n)
            } else {
                build_fp16_matmul_model(key.m, key.k, key.n)
            };

            let mut raw_model: *mut c_void = core::ptr::null_mut();
            let rc_read = unsafe {
                (self.fns.read_model_from_memory_buffer)(
                    self.core.core,
                    model_bytes.as_ptr().cast::<c_char>(),
                    model_bytes.len(),
                    core::ptr::null(),
                    &raw mut raw_model,
                )
            };
            self.fns
                .check(rc_read, "ov_core_read_model_from_memory_buffer")?;
            if raw_model.is_null() {
                return Err(NpuError::CompileFailed(
                    "OpenVINO returned null ov_model_t".into(),
                ));
            }

            let mut compiled: *mut c_void = core::ptr::null_mut();
            let rc_compile = if let Some(compile_props) = self.fns.compile_model_props {
                let props = [
                    OvProperty {
                        key: c"PERFORMANCE_HINT".as_ptr(),
                        value: c"LATENCY".as_ptr(),
                    },
                    OvProperty {
                        key: c"NPU_TURBO".as_ptr(),
                        value: c"YES".as_ptr(),
                    },
                ];
                let rc1 = unsafe {
                    compile_props(
                        self.core.core,
                        raw_model,
                        c"NPU".as_ptr(),
                        props.len(),
                        props.as_ptr(),
                        &raw mut compiled,
                    )
                };
                if rc1 == OV_STATUS_OK && !compiled.is_null() {
                    rc1
                } else {
                    compiled = core::ptr::null_mut();
                    unsafe {
                        compile_props(
                            self.core.core,
                            raw_model,
                            c"NPU".as_ptr(),
                            0,
                            core::ptr::null(),
                            &raw mut compiled,
                        )
                    }
                }
            } else {
                unsafe {
                    (self.fns.compile_model_zero_props)(
                        self.core.core,
                        raw_model,
                        c"NPU".as_ptr(),
                        0,
                        &raw mut compiled,
                    )
                }
            };

            unsafe { (self.fns.model_free)(raw_model) };
            self.fns.check(rc_compile, "ov_core_compile_model(NPU)")?;
            if compiled.is_null() {
                return Err(NpuError::CompileFailed(
                    "OpenVINO returned null ov_compiled_model_t".into(),
                ));
            }

            self.try_export_to_cache(compiled, &art_key);
            Ok(OvCompiledModelHandle {
                compiled,
                fns: Arc::clone(&self.fns),
            })
        }

        fn get_or_compile_session(&self, key: SessionKey) -> Result<Arc<OvCompiledSession>> {
            {
                let guard = self
                    .sessions
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(sess) = guard.get(&key) {
                    return Ok(Arc::clone(sess));
                }
            }

            let compiled = self.compile_graph(key)?;
            let mut raw_req: *mut c_void = core::ptr::null_mut();
            let rc =
                unsafe { (self.fns.create_infer_request)(compiled.compiled, &raw mut raw_req) };
            self.fns
                .check(rc, "ov_compiled_model_create_infer_request")?;
            if raw_req.is_null() {
                return Err(NpuError::CompileFailed(
                    "OpenVINO returned null ov_infer_request_t".into(),
                ));
            }

            let session = Arc::new(OvCompiledSession {
                infer_req: Mutex::new(OvInferRequestHandle {
                    req: raw_req,
                    fns: Arc::clone(&self.fns),
                }),
                _compiled: compiled,
            });
            let mut guard = self
                .sessions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = guard.entry(key).or_insert_with(|| Arc::clone(&session));
            Ok(Arc::clone(entry))
        }

        fn wrap_f16_host_tensor(&self, data: &[u16], dims: &mut [i64; 2]) -> Result<OvTensorGuard> {
            let mut raw: *mut c_void = core::ptr::null_mut();
            let shape = OvShape {
                rank: 2,
                dims: dims.as_mut_ptr(),
            };
            let rc = unsafe {
                (self.fns.tensor_create_from_host_ptr)(
                    OV_ELEMENT_F16,
                    shape,
                    data.as_ptr() as *mut c_void,
                    &raw mut raw,
                )
            };
            self.fns.check(rc, "ov_tensor_create_from_host_ptr")?;
            if raw.is_null() {
                return Err(NpuError::ExecutionFailed(
                    "ov_tensor_create_from_host_ptr returned null".into(),
                ));
            }
            Ok(OvTensorGuard {
                tensor: raw,
                fns: Arc::clone(&self.fns),
            })
        }

        fn read_output_f16(
            &self,
            req: *mut c_void,
            output_idx: usize,
            elems: usize,
        ) -> Result<Vec<u16>> {
            let mut raw_out: *mut c_void = core::ptr::null_mut();
            let rc =
                unsafe { (self.fns.get_output_tensor_by_index)(req, output_idx, &raw mut raw_out) };
            self.fns
                .check(rc, "ov_infer_request_get_output_tensor_by_index")?;
            if raw_out.is_null() {
                return Err(NpuError::ExecutionFailed(
                    "OpenVINO returned null output tensor".into(),
                ));
            }
            let out_guard = OvTensorGuard {
                tensor: raw_out,
                fns: Arc::clone(&self.fns),
            };
            let mut ptr: *mut c_void = core::ptr::null_mut();
            let rc_ptr = unsafe { (self.fns.tensor_data)(out_guard.tensor, &raw mut ptr) };
            self.fns.check(rc_ptr, "ov_tensor_data")?;
            if ptr.is_null() {
                return Err(NpuError::ExecutionFailed(
                    "ov_tensor_data returned null pointer".into(),
                ));
            }
            // SAFETY: OpenVINO guarantees output buffer has at least `bucket_m * n >= m * n` FP16 elements.
            let slice = unsafe { core::slice::from_raw_parts(ptr.cast::<u16>(), elems) };
            Ok(slice.to_vec())
        }

        fn run_single_bucket_f16(
            &self,
            x_f16: &[u16],
            w_kn_f16: &[u16],
            m: usize,
            k: usize,
            n: usize,
        ) -> Result<Vec<u16>> {
            let bucket_m = Self::select_m_bucket(m);
            let sess = self.get_or_compile_session(SessionKey {
                dual: false,
                m: bucket_m,
                k,
                n,
            })?;

            let mut x_padded;
            let x_slice: &[u16] = if m == bucket_m {
                &x_f16[..m * k]
            } else {
                x_padded = vec![0u16; bucket_m * k];
                x_padded[..m * k].copy_from_slice(&x_f16[..m * k]);
                &x_padded
            };

            let mut x_dims = [bucket_m as i64, k as i64];
            let mut w_dims = [k as i64, n as i64];
            let tx = self.wrap_f16_host_tensor(x_slice, &mut x_dims)?;
            let tw = self.wrap_f16_host_tensor(&w_kn_f16[..k * n], &mut w_dims)?;

            let req_guard = sess
                .infer_req
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let rc0 = unsafe { (self.fns.set_input_tensor_by_index)(req_guard.req, 0, tx.tensor) };
            self.fns
                .check(rc0, "ov_infer_request_set_input_tensor(0)")?;
            let rc1 = unsafe { (self.fns.set_input_tensor_by_index)(req_guard.req, 1, tw.tensor) };
            self.fns
                .check(rc1, "ov_infer_request_set_input_tensor(1)")?;
            let rc_run = unsafe { (self.fns.infer)(req_guard.req) };
            self.fns
                .check(rc_run, "ov_infer_request_infer(NPU MatMul)")?;

            let out = self.read_output_f16(req_guard.req, 0, m * n)?;
            drop(req_guard);
            drop(tw);
            drop(tx);
            Ok(out)
        }

        fn run_dual_bucket_f16(
            &self,
            x_f16: &[u16],
            w0_kn_f16: &[u16],
            w1_kn_f16: &[u16],
            m: usize,
            k: usize,
            n: usize,
        ) -> Result<(Vec<u16>, Vec<u16>)> {
            let bucket_m = Self::select_m_bucket(m);
            let sess = self.get_or_compile_session(SessionKey {
                dual: true,
                m: bucket_m,
                k,
                n,
            })?;

            let mut x_padded;
            let x_slice: &[u16] = if m == bucket_m {
                &x_f16[..m * k]
            } else {
                x_padded = vec![0u16; bucket_m * k];
                x_padded[..m * k].copy_from_slice(&x_f16[..m * k]);
                &x_padded
            };

            let mut x_dims = [bucket_m as i64, k as i64];
            let mut w0_dims = [k as i64, n as i64];
            let mut w1_dims = [k as i64, n as i64];
            let tx = self.wrap_f16_host_tensor(x_slice, &mut x_dims)?;
            let tw0 = self.wrap_f16_host_tensor(&w0_kn_f16[..k * n], &mut w0_dims)?;
            let tw1 = self.wrap_f16_host_tensor(&w1_kn_f16[..k * n], &mut w1_dims)?;

            let req_guard = sess
                .infer_req
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let rc0 = unsafe { (self.fns.set_input_tensor_by_index)(req_guard.req, 0, tx.tensor) };
            self.fns
                .check(rc0, "ov_infer_request_set_input_tensor(0)")?;
            let rc1 = unsafe { (self.fns.set_input_tensor_by_index)(req_guard.req, 1, tw0.tensor) };
            self.fns
                .check(rc1, "ov_infer_request_set_input_tensor(1)")?;
            let rc2 = unsafe { (self.fns.set_input_tensor_by_index)(req_guard.req, 2, tw1.tensor) };
            self.fns
                .check(rc2, "ov_infer_request_set_input_tensor(2)")?;
            let rc_run = unsafe { (self.fns.infer)(req_guard.req) };
            self.fns
                .check(rc_run, "ov_infer_request_infer(NPU DualMatMul)")?;

            let y0 = self.read_output_f16(req_guard.req, 0, m * n)?;
            let y1 = self.read_output_f16(req_guard.req, 1, m * n)?;
            drop(req_guard);
            drop(tw1);
            drop(tw0);
            drop(tx);
            Ok((y0, y1))
        }

        /// Execute `out_f16[m, n] = x_f16[m, k] * w_kn_f16[k, n]`, tiling `M > 256` and
        /// `K/N > 5376` onto canonical static Intel NPU tiles.
        pub fn execute_f16(
            &self,
            x_f16: &[u16],
            w_kn_f16: &[u16],
            m: usize,
            k: usize,
            n: usize,
        ) -> Result<Vec<u16>> {
            if x_f16.len() < m * k || w_kn_f16.len() < k * n {
                return Err(NpuError::ShapeMismatch(format!(
                    "Intel NPU f16 input len mismatch for [{m}x{k}x{n}]"
                )));
            }
            if m == 0 || k == 0 || n == 0 {
                return Ok(Vec::new());
            }

            if k <= INTEL_MAX_DIRECT_DIM && n <= INTEL_MAX_DIRECT_DIM {
                if m <= 256 {
                    return self.run_single_bucket_f16(x_f16, w_kn_f16, m, k, n);
                }
                let mut out = Vec::with_capacity(m * n);
                let mut row = 0;
                while row < m {
                    let chunk = (m - row).min(256);
                    let y = self.run_single_bucket_f16(
                        &x_f16[row * k..(row + chunk) * k],
                        w_kn_f16,
                        chunk,
                        k,
                        n,
                    )?;
                    out.extend_from_slice(&y);
                    row += chunk;
                }
                return Ok(out);
            }

            let k_tile = if k <= INTEL_MAX_DIRECT_DIM {
                k
            } else {
                INTEL_TILE_DIM
            };
            let n_tile = if n <= INTEL_MAX_DIRECT_DIM {
                n
            } else {
                INTEL_TILE_DIM
            };
            let mut acc_f32 = vec![0.0f32; m * n];
            let mut x_tile_buf = vec![0u16; 256 * k_tile];
            let mut w_tile_buf = vec![0u16; k_tile * n_tile];

            let mut m0 = 0;
            while m0 < m {
                let cm = (m - m0).min(256);
                let mut n0 = 0;
                while n0 < n {
                    let cn = (n - n0).min(n_tile);
                    let mut k0 = 0;
                    while k0 < k {
                        let ck = (k - k0).min(k_tile);
                        if ck == k_tile && k0 == 0 && k == k_tile {
                            x_tile_buf[..cm * k_tile]
                                .copy_from_slice(&x_f16[m0 * k..(m0 + cm) * k]);
                        } else {
                            x_tile_buf[..cm * k_tile].fill(0);
                            for r in 0..cm {
                                let src = &x_f16[(m0 + r) * k + k0..(m0 + r) * k + k0 + ck];
                                x_tile_buf[r * k_tile..r * k_tile + ck].copy_from_slice(src);
                            }
                        }
                        if ck == k_tile && cn == n_tile && n == n_tile && k == k_tile {
                            w_tile_buf.copy_from_slice(&w_kn_f16[..k_tile * n_tile]);
                        } else {
                            w_tile_buf.fill(0);
                            for kr in 0..ck {
                                let src = &w_kn_f16[(k0 + kr) * n + n0..(k0 + kr) * n + n0 + cn];
                                w_tile_buf[kr * n_tile..kr * n_tile + cn].copy_from_slice(src);
                            }
                        }
                        let y_tile = self.run_single_bucket_f16(
                            &x_tile_buf[..cm * k_tile],
                            &w_tile_buf,
                            cm,
                            k_tile,
                            n_tile,
                        )?;
                        for r in 0..cm {
                            let dst = &mut acc_f32[(m0 + r) * n + n0..(m0 + r) * n + n0 + cn];
                            let src = &y_tile[r * n_tile..r * n_tile + cn];
                            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                                *d += f16_bits_to_f32(s);
                            }
                        }
                        k0 += ck;
                    }
                    n0 += cn;
                }
                m0 += cm;
            }
            Ok(acc_f32.par_iter().map(|&v| f32_to_f16_bits(v)).collect())
        }
    }

    impl GemmExecutor for IntelOpenVinoNpuExecutor {
        fn name(&self) -> &'static str {
            "intel-openvino-npu"
        }

        fn supports_dtype(&self, dtype: DType) -> bool {
            matches!(dtype, DType::F16 | DType::Q8_0 | DType::Q4_0)
        }

        fn supports_f16_gemm(&self) -> bool {
            true
        }

        fn gemm_f16(
            &self,
            x_f16: &[u16],
            w_kn_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
        ) -> Result<Vec<u16>> {
            self.execute_f16(x_f16, w_kn_f16, batch, cols, rows)
        }

        fn gemm_f32_with_f16_weights(
            &self,
            x_f32: &[f32],
            w_kn_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
        ) -> Result<Vec<f32>> {
            if x_f32.len() < batch * cols {
                return Err(NpuError::ShapeMismatch(format!(
                    "x_f32 len {} < batch*cols ({batch}*{cols})",
                    x_f32.len()
                )));
            }
            let x_f16: Vec<u16> = x_f32[..batch * cols]
                .par_iter()
                .map(|&v| f32_to_f16_bits(v))
                .collect();
            let y_f16 = self.execute_f16(&x_f16, w_kn_f16, batch, cols, rows)?;
            Ok(y_f16.par_iter().map(|&b| f16_bits_to_f32(b)).collect())
        }

        fn gemm_dual_f32_with_f16_weights(
            &self,
            x_f32: &[f32],
            w0_kn_f16: &[u16],
            w1_kn_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
        ) -> Result<(Vec<f32>, Vec<f32>)> {
            if batch <= 256 && cols <= INTEL_MAX_DIRECT_DIM && rows <= INTEL_MAX_DIRECT_DIM {
                if x_f32.len() < batch * cols
                    || w0_kn_f16.len() < cols * rows
                    || w1_kn_f16.len() < cols * rows
                {
                    return Err(NpuError::ShapeMismatch(
                        "dual Intel NPU GEMM buffer too small".into(),
                    ));
                }
                let x_f16: Vec<u16> = x_f32[..batch * cols]
                    .par_iter()
                    .map(|&v| f32_to_f16_bits(v))
                    .collect();
                let (y0_h, y1_h) =
                    self.run_dual_bucket_f16(&x_f16, w0_kn_f16, w1_kn_f16, batch, cols, rows)?;
                let y0 = y0_h.par_iter().map(|&b| f16_bits_to_f32(b)).collect();
                let y1 = y1_h.par_iter().map(|&b| f16_bits_to_f32(b)).collect();
                return Ok((y0, y1));
            }
            let y0 = self.gemm_f32_with_f16_weights(x_f32, w0_kn_f16, batch, cols, rows)?;
            let y1 = self.gemm_f32_with_f16_weights(x_f32, w1_kn_f16, batch, cols, rows)?;
            Ok((y0, y1))
        }

        fn gemm_q8_0_soa(
            &self,
            qs_u32: &[u32],
            scales_u32: &[u32],
            x_f32: &[f32],
            batch: usize,
            rows: usize,
            cols: usize,
            qs_row_stride_u32: usize,
            scales_per_row_u32: usize,
        ) -> Result<Vec<f32>> {
            if !cols.is_multiple_of(32) {
                return Err(NpuError::ShapeMismatch(format!(
                    "Q8_0 cols must be divisible by 32, got {cols}"
                )));
            }
            let blocks_per_row = cols / 32;
            if qs_row_stride_u32 < blocks_per_row * 8
                || scales_per_row_u32 < blocks_per_row.div_ceil(2)
                || qs_u32.len() < rows * qs_row_stride_u32
                || scales_u32.len() < rows * scales_per_row_u32
            {
                return Err(NpuError::ShapeMismatch(
                    "Q8_0SoA buffer smaller than declared matrix".into(),
                ));
            }
            let mut w_kn = vec![0u16; cols * rows];
            w_kn.par_chunks_mut(rows)
                .enumerate()
                .for_each(|(c, dst_row)| {
                    let blk = c / 32;
                    let within = c % 32;
                    let word_idx = blk * 8 + (within / 4);
                    let byte_shift = (within % 4) * 8;
                    for (r, dst) in dst_row.iter_mut().enumerate() {
                        let sw = scales_u32[r * scales_per_row_u32 + (blk / 2)];
                        let s_bits = if blk % 2 == 0 {
                            (sw & 0xFFFF) as u16
                        } else {
                            (sw >> 16) as u16
                        };
                        let d = f16_bits_to_f32(s_bits);
                        let q_word = qs_u32[r * qs_row_stride_u32 + word_idx];
                        let q = ((q_word >> byte_shift) as u8) as i8;
                        *dst = f32_to_f16_bits(d * (q as f32));
                    }
                });
            self.gemm_f32_with_f16_weights(x_f32, &w_kn, batch, cols, rows)
        }

        fn gemm_q4_0_soa(
            &self,
            qs_u32: &[u32],
            scales_u32: &[u32],
            x_f32: &[f32],
            batch: usize,
            rows: usize,
            cols: usize,
            scales_per_row_u32: usize,
        ) -> Result<Vec<f32>> {
            if !cols.is_multiple_of(32) {
                return Err(NpuError::ShapeMismatch(format!(
                    "Q4_0 cols must be divisible by 32, got {cols}"
                )));
            }
            let blocks_per_row = cols / 32;
            if scales_per_row_u32 < blocks_per_row.div_ceil(2)
                || qs_u32.len() < rows * blocks_per_row * 4
                || scales_u32.len() < rows * scales_per_row_u32
            {
                return Err(NpuError::ShapeMismatch(
                    "Q4_0SoA buffer smaller than declared matrix".into(),
                ));
            }
            let mut w_kn = vec![0u16; cols * rows];
            w_kn.par_chunks_mut(rows)
                .enumerate()
                .for_each(|(c, dst_row)| {
                    let blk = c / 32;
                    let within = c % 32;
                    let half_idx = within & 15;
                    let word_idx = blk * 4 + (half_idx / 4);
                    let byte_shift = (half_idx % 4) * 8;
                    let hi_nibble = within >= 16;
                    for (r, dst) in dst_row.iter_mut().enumerate() {
                        let sw = scales_u32[r * scales_per_row_u32 + (blk / 2)];
                        let s_bits = if blk % 2 == 0 {
                            (sw & 0xFFFF) as u16
                        } else {
                            (sw >> 16) as u16
                        };
                        let d = f16_bits_to_f32(s_bits);
                        let byte = ((qs_u32[r * blocks_per_row * 4 + word_idx] >> byte_shift)
                            & 0xFF) as u8;
                        let nib = if hi_nibble { byte >> 4 } else { byte & 0x0F };
                        *dst = f32_to_f16_bits(d * ((nib as i32 - 8) as f32));
                    }
                });
            self.gemm_f32_with_f16_weights(x_f32, &w_kn, batch, cols, rows)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{
        f32_to_f16_bits, quantize_q4_0_row, quantize_q8_0_row, repack_q4_0, repack_q8_0,
    };

    #[test]
    fn intel_npu_buckets_usm_alignment_and_packing() {
        assert_eq!(select_intel_bucket(1), Some(1));
        assert_eq!(select_intel_bucket(24), Some(32));
        assert_eq!(select_intel_bucket(128), Some(128));
        assert_eq!(select_intel_bucket(300), None);

        assert_eq!(intel_usm_aligned_bytes(1), 64);
        assert_eq!(intel_usm_aligned_bytes(64), 64);
        assert_eq!(intel_usm_aligned_bytes(65), 128);

        let src: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.1).collect();
        let raw_q8 = quantize_q8_0_row(&src).unwrap();
        let rep_q8 = repack_q8_0(&raw_q8, 1, 64).unwrap();
        let packed_w8 = pack_q8_0_for_intel_npu(
            &rep_q8.qs,
            &rep_q8.scales,
            1,
            64,
            16,
            rep_q8.scales_per_row_u32,
        )
        .unwrap();
        assert_eq!(packed_w8.weights_i8.len(), 64);
        assert_eq!(packed_w8.block_scales_f16.len(), 2);
        assert_eq!(packed_w8.block_scales_f32.len(), 2);

        let raw_q4 = quantize_q4_0_row(&src).unwrap();
        let rep_q4 = repack_q4_0(&raw_q4, 1, 64).unwrap();
        let packed_w4 =
            pack_q4_0_for_intel_npu(&rep_q4.qs, &rep_q4.scales, 1, 64, rep_q4.scales_per_row_u32)
                .unwrap();
        assert_eq!(packed_w4.nibbles_u8.len(), 32);
        assert_eq!(packed_w4.block_scales_f16.len(), 2);
    }

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    #[test]
    fn intel_openvino_npu_live_f16_single_dual_tiled_and_cache_parity() {
        use crate::npu::backend::GemmExecutor;
        use crate::npu::cache::ArtifactCache;

        let require_live = std::env::var("DUBU_REQUIRE_NPU_TESTS")
            .or_else(|_| std::env::var("DUBU_REQUIRE_GPU_TESTS"))
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

        let tmp = tempfile::tempdir().unwrap();
        let exec = match IntelOpenVinoNpuExecutor::try_new(
            None,
            Some("test-intel-ov-npu".to_owned()),
            Some(tmp.path().to_path_buf()),
        ) {
            Ok(e) => e,
            Err(err) => {
                assert!(
                    !require_live,
                    "Intel OpenVINO NPU required by DUBU_REQUIRE_GPU_TESTS/DUBU_REQUIRE_NPU_TESTS but failed: {err}"
                );
                eprintln!("[intel-npu-parity] skipped (no live Intel OpenVINO NPU on host: {err})");
                return;
            }
        };

        let info = exec.device_info();
        eprintln!(
            "[intel-npu-parity] device=\"{}\" driver={:?} mem_bytes={:?} backend={}",
            info.full_device_name,
            info.driver_version,
            info.total_mem_bytes,
            exec.name()
        );

        let ref_matmul_f64 =
            |x_f32: &[f32], w_kn_f16: &[u16], m: usize, k: usize, n: usize| -> Vec<f32> {
                let mut out = vec![0.0f32; m * n];
                for i in 0..m {
                    for j in 0..n {
                        let mut acc = 0.0f64;
                        for p in 0..k {
                            let xv = f16_bits_to_f32(f32_to_f16_bits(x_f32[i * k + p])) as f64;
                            let wv = f16_bits_to_f32(w_kn_f16[p * n + j]) as f64;
                            acc += xv * wv;
                        }
                        out[i * n + j] = acc as f32;
                    }
                }
                out
            };

        // 1. Single FP16 MatMul [64, 512] x [512, 512]
        let (m, k, n) = (64usize, 512usize, 512usize);
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.025)
            .collect();
        let w0: Vec<u16> = (0..k * n)
            .map(|i| f32_to_f16_bits((((i * 13 + 5) % 31) as f32 - 15.0) * 0.02))
            .collect();
        let w1: Vec<u16> = (0..k * n)
            .map(|i| f32_to_f16_bits((((i * 19 + 7) % 27) as f32 - 13.0) * 0.02))
            .collect();

        let y0 = exec.gemm_f32_with_f16_weights(&x, &w0, m, k, n).unwrap();
        let ref0 = ref_matmul_f64(&x, &w0, m, k, n);
        let err_single = y0
            .iter()
            .zip(ref0.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err_single < 1e-2,
            "single FP16 MatMul max_abs_err={err_single:.5} >= 1e-2"
        );

        // 2. Dual FP16 MatMul [64, 512] x ([512, 512], [512, 512])
        let (dy0, dy1) = exec
            .gemm_dual_f32_with_f16_weights(&x, &w0, &w1, m, k, n)
            .unwrap();
        let ref1 = ref_matmul_f64(&x, &w1, m, k, n);
        let err_dual0 = dy0
            .iter()
            .zip(ref0.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let err_dual1 = dy1
            .iter()
            .zip(ref1.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err_dual0 < 1e-2 && err_dual1 < 1e-2,
            "dual FP16 MatMul max_abs_err=({err_dual0:.5}, {err_dual1:.5}) >= 1e-2"
        );

        // 3. M-chunked MatMul (M=300 > 256)
        let m_big = 300usize;
        let x_big: Vec<f32> = (0..m_big * 128)
            .map(|i| (((i * 11 + 1) % 23) as f32 - 11.0) * 0.03)
            .collect();
        let w_big: Vec<u16> = (0..128 * 128)
            .map(|i| f32_to_f16_bits((((i * 7 + 3) % 19) as f32 - 9.0) * 0.03))
            .collect();
        let y_big = exec
            .gemm_f32_with_f16_weights(&x_big, &w_big, m_big, 128, 128)
            .unwrap();
        let ref_big = ref_matmul_f64(&x_big, &w_big, m_big, 128, 128);
        let err_big = y_big
            .iter()
            .zip(ref_big.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err_big < 1e-2,
            "M=300 tiled FP16 MatMul max_abs_err={err_big:.5} >= 1e-2"
        );

        // 4. Warm ArtifactCache reload (.dubu-npu persisted & re-imported via ov_core_import_model)
        let cache = ArtifactCache::new(tmp.path());
        assert!(
            cache.total_bytes() > 0,
            "expected compiled Intel NPU blob persisted in ArtifactCache"
        );
        let exec2 = IntelOpenVinoNpuExecutor::try_new(
            None,
            Some("test-intel-ov-npu".to_owned()),
            Some(tmp.path().to_path_buf()),
        )
        .unwrap();
        let y0_warm = exec2.gemm_f32_with_f16_weights(&x, &w0, m, k, n).unwrap();
        let err_warm = y0_warm
            .iter()
            .zip(ref0.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err_warm < 1e-2,
            "warm cached FP16 MatMul max_abs_err={err_warm:.5} >= 1e-2"
        );

        eprintln!(
            "[intel-npu-parity] PASS single={err_single:.5} dual=({err_dual0:.5},{err_dual1:.5}) tiled_m300={err_big:.5} warm_cache={err_warm:.5} cache_bytes={}",
            cache.total_bytes()
        );
    }
}
