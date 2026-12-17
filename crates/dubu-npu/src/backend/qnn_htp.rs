use dubu_core::f16_bits_to_f32;

use crate::error::{NpuError, Result};

/// Standard static sequence-length buckets used for AOT QNN HTP graph compilation.
pub const QNN_STATIC_BUCKETS: &[usize] = &[1, 16, 32, 64, 128, 256];

/// Select the smallest static QNN HTP shape bucket `>= seq_len`, or `None` if a dynamic chunking loop
/// must split `seq_len` into `128`-token tiles first.
pub fn select_static_bucket(seq_len: usize) -> Option<usize> {
    QNN_STATIC_BUCKETS.iter().copied().find(|&b| b >= seq_len)
}

/// QNN-friendly symmetric INT8 weight + f32 per-block/channel scale tensor pack extracted from DUBU `Q8_0SoA`.
#[derive(Debug, Clone, PartialEq)]
pub struct QnnPackedW8 {
    pub rows: usize,
    pub cols: usize,
    pub weights_i8: Vec<i8>,
    pub block_scales_f32: Vec<f32>,
}

/// QNN-friendly symmetric INT4 nibble weight (2 weights per byte, offset-free `-8..=7`) + f32 scale tensor
/// extracted from DUBU `Q4_0SoA`.
#[derive(Debug, Clone, PartialEq)]
pub struct QnnPackedW4 {
    pub rows: usize,
    pub cols: usize,
    pub nibbles_u8: Vec<u8>,
    pub block_scales_f32: Vec<f32>,
}

/// Repack DUBU `Q8_0SoA` (`qs_u32`, `scales_u32`) into contiguous row-major `i8` + `f32` block scales
/// ready for QNN HTP `Qnn_Tensor_t` upload.
pub fn pack_q8_0_for_qnn(
    qs_u32: &[u32],
    scales_u32: &[u32],
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) -> Result<QnnPackedW8> {
    if !cols.is_multiple_of(32) {
        return Err(NpuError::ShapeMismatch(format!(
            "QNN Q8_0 pack requires cols divisible by 32, got {cols}"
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
            block_scales_f32.push(f16_bits_to_f32(s_bits));
            for w in 0..8 {
                let bytes = q_row[b * 8 + w].to_le_bytes();
                for byte in bytes {
                    weights_i8.push(byte as i8);
                }
            }
        }
    }

    Ok(QnnPackedW8 {
        rows,
        cols,
        weights_i8,
        block_scales_f32,
    })
}

/// Repack DUBU `Q4_0SoA` (`qs_u32`, `scales_u32`) into sequential `QnnPackedW4` nibbles where adjacent
/// columns `(2k, 2k+1)` share one byte in QNN HTP packed `QNN_DATATYPE_SFIXED_POINT_4` order.
pub fn pack_q4_0_for_qnn(
    qs_u32: &[u32],
    scales_u32: &[u32],
    rows: usize,
    cols: usize,
    scales_per_row_u32: usize,
) -> Result<QnnPackedW4> {
    if !cols.is_multiple_of(32) {
        return Err(NpuError::ShapeMismatch(format!(
            "QNN Q4_0 pack requires cols divisible by 32, got {cols}"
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
            block_scales_f32.push(f16_bits_to_f32(s_bits));

            // Reorder GGML split-half nibbles (0..16 in low nibbles, 16..32 in high nibbles)
            // into sequential pairs (2k, 2k+1) for QNN HTP.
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

    Ok(QnnPackedW4 {
        rows,
        cols,
        nibbles_u8,
        block_scales_f32,
    })
}

/// Decoded QNN provider version and metadata from `QnnInterface_getProviders`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QnnProviderInfo {
    pub backend_id: u32,
    pub provider_name: String,
    pub core_api_version: (u32, u32, u32),
    pub backend_api_version: (u32, u32, u32),
}

/// Probe `QnnInterface_getProviders` provider metadata on Windows if `QnnHtp.dll` is present.
#[cfg(target_os = "windows")]
pub fn query_qnn_provider_info(dll_path: &std::path::Path) -> Result<QnnProviderInfo> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct QnnVersion {
        major: u32,
        minor: u32,
        patch: u32,
    }
    #[repr(C)]
    struct QnnInterfaceHeader {
        backend_id: u32,
        _pad: u32,
        provider_name: *const core::ffi::c_char,
        core_api_version: QnnVersion,
        backend_api_version: QnnVersion,
    }

    type GetProvidersFn = unsafe extern "C" fn(
        provider_list: *mut *const *const QnnInterfaceHeader,
        num: *mut u32,
    ) -> u32;

    let dll = crate::win_dll::WinDll::open(dll_path, false)
        .map_err(|_| NpuError::RuntimeLoad(format!("failed to load {}", dll_path.display())))?;
    let sym = dll
        .symbol(c"QnnInterface_getProviders")
        .ok_or_else(|| NpuError::RuntimeLoad("QnnInterface_getProviders symbol missing".into()))?;

    // SAFETY: symbol matches QNN 2.x `QnnInterface_getProviders` signature.
    let get_providers: GetProvidersFn = unsafe { core::mem::transmute(sym) };
    let mut list: *const *const QnnInterfaceHeader = core::ptr::null();
    let mut num: u32 = 0;
    let rc = unsafe { get_providers(&raw mut list, &raw mut num) };
    if rc == 0 && num > 0 && !list.is_null() {
        let first = unsafe { *list };
        if !first.is_null() {
            let hdr = unsafe { &*first };
            let provider_name = if hdr.provider_name.is_null() {
                String::new()
            } else {
                unsafe { core::ffi::CStr::from_ptr(hdr.provider_name) }
                    .to_string_lossy()
                    .into_owned()
            };
            Ok(QnnProviderInfo {
                backend_id: hdr.backend_id,
                provider_name,
                core_api_version: (
                    hdr.core_api_version.major,
                    hdr.core_api_version.minor,
                    hdr.core_api_version.patch,
                ),
                backend_api_version: (
                    hdr.backend_api_version.major,
                    hdr.backend_api_version.minor,
                    hdr.backend_api_version.patch,
                ),
            })
        } else {
            Err(NpuError::RuntimeLoad("null QNN provider entry".into()))
        }
    } else {
        Err(NpuError::RuntimeLoad(format!(
            "QnnInterface_getProviders returned status {rc} (count={num})"
        )))
    }
}

/// Probe `QnnInterface_getProviders` core API version `(major, minor, patch)` on Windows.
#[cfg(target_os = "windows")]
pub fn query_qnn_api_version(dll_path: &std::path::Path) -> Result<(u32, u32, u32)> {
    query_qnn_provider_info(dll_path).map(|info| info.core_api_version)
}

#[cfg(target_os = "windows")]
pub mod windows_ort_qnn {
    use std::collections::HashMap;
    use std::ffi::{CStr, CString, OsStr, c_char, c_int, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};

    use dubu_core::{DType, f16_bits_to_f32, f32_to_f16_bits};
    use rayon::prelude::*;

    use crate::backend::NpuGemmExecutor;
    use crate::cache::NpuArtifactCache;
    use crate::error::{NpuError, Result};
    use crate::onnx_proto::{build_fp16_dual_matmul_model, build_fp16_matmul_model};
    use crate::win_dll::WinDll;

    const ORT_API_VERSION: u32 = 22;
    const ORT_LOGGING_LEVEL_FATAL: c_int = 4;
    const ORT_ARENA_ALLOCATOR: c_int = 1;
    const ORT_MEM_TYPE_DEFAULT: c_int = 0;
    const ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: c_int = 10;

    // Exact 0-based `struct OrtApi` v22 function table indices verified against onnxruntime_c_api.h.
    const IDX_GET_ERROR_MESSAGE: usize = 2;
    const IDX_CREATE_ENV: usize = 3;
    const IDX_CREATE_SESSION: usize = 7;
    const IDX_CREATE_SESSION_FROM_ARRAY: usize = 8;
    const IDX_RUN: usize = 9;
    const IDX_CREATE_SESSION_OPTIONS: usize = 10;
    const IDX_CREATE_TENSOR_WITH_DATA: usize = 49;
    const IDX_GET_TENSOR_MUTABLE_DATA: usize = 51;
    const IDX_CREATE_CPU_MEMORY_INFO: usize = 69;
    const IDX_RELEASE_ENV: usize = 92;
    const IDX_RELEASE_STATUS: usize = 93;
    const IDX_RELEASE_MEMORY_INFO: usize = 94;
    const IDX_RELEASE_SESSION: usize = 95;
    const IDX_RELEASE_VALUE: usize = 96;
    const IDX_RELEASE_SESSION_OPTIONS: usize = 100;
    const IDX_GET_AVAILABLE_PROVIDERS: usize = 125;
    const IDX_RELEASE_AVAILABLE_PROVIDERS: usize = 126;
    const IDX_ADD_SESSION_CONFIG_ENTRY: usize = 130;
    const IDX_SESSION_OPTIONS_APPEND_EP: usize = 216;

    const QNN_MATMUL_BUCKETS: &[usize] = &[32, 64, 128, 256];
    const QNN_TILE_DIM: usize = 4096;
    const QNN_MAX_DIRECT_DIM: usize = 5376;

    #[repr(C)]
    struct OrtApiBase {
        get_api: Option<unsafe extern "system" fn(version: u32) -> *const *const c_void>,
        get_version_string: Option<unsafe extern "system" fn() -> *const c_char>,
    }

    type GetApiBaseFn = unsafe extern "system" fn() -> *const OrtApiBase;
    type GetErrorMessageFn = unsafe extern "system" fn(status: *const c_void) -> *const c_char;
    type ReleaseStatusFn = unsafe extern "system" fn(status: *mut c_void);
    type CreateEnvFn = unsafe extern "system" fn(
        log_level: c_int,
        log_id: *const c_char,
        out: *mut *mut c_void,
    ) -> *mut c_void;
    type ReleaseEnvFn = unsafe extern "system" fn(env: *mut c_void);
    type CreateSessionOptionsFn = unsafe extern "system" fn(out: *mut *mut c_void) -> *mut c_void;
    type ReleaseSessionOptionsFn = unsafe extern "system" fn(opts: *mut c_void);
    type AddSessionConfigEntryFn = unsafe extern "system" fn(
        opts: *mut c_void,
        config_key: *const c_char,
        config_value: *const c_char,
    ) -> *mut c_void;
    type AppendEpFn = unsafe extern "system" fn(
        opts: *mut c_void,
        provider_name: *const c_char,
        provider_options_keys: *const *const c_char,
        provider_options_values: *const *const c_char,
        num_keys: usize,
    ) -> *mut c_void;
    type GetAvailableProvidersFn = unsafe extern "system" fn(
        out_ptr: *mut *mut *mut c_char,
        provider_length: *mut c_int,
    ) -> *mut c_void;
    type ReleaseAvailableProvidersFn =
        unsafe extern "system" fn(ptr: *mut *mut c_char, providers_length: c_int) -> *mut c_void;
    type CreateSessionFn = unsafe extern "system" fn(
        env: *const c_void,
        model_path: *const u16,
        opts: *const c_void,
        out: *mut *mut c_void,
    ) -> *mut c_void;
    type CreateSessionFromArrayFn = unsafe extern "system" fn(
        env: *const c_void,
        model_data: *const c_void,
        model_data_length: usize,
        opts: *const c_void,
        out: *mut *mut c_void,
    ) -> *mut c_void;
    type ReleaseSessionFn = unsafe extern "system" fn(session: *mut c_void);
    type CreateCpuMemoryInfoFn = unsafe extern "system" fn(
        alloc_type: c_int,
        mem_type: c_int,
        out: *mut *mut c_void,
    ) -> *mut c_void;
    type ReleaseMemoryInfoFn = unsafe extern "system" fn(info: *mut c_void);
    type CreateTensorWithDataFn = unsafe extern "system" fn(
        info: *const c_void,
        p_data: *mut c_void,
        p_data_len: usize,
        shape: *const i64,
        shape_len: usize,
        elem_type: c_int,
        out: *mut *mut c_void,
    ) -> *mut c_void;
    type GetTensorMutableDataFn =
        unsafe extern "system" fn(value: *mut c_void, out: *mut *mut c_void) -> *mut c_void;
    type ReleaseValueFn = unsafe extern "system" fn(value: *mut c_void);
    type RunFn = unsafe extern "system" fn(
        session: *mut c_void,
        run_options: *const c_void,
        input_names: *const *const c_char,
        inputs: *const *const c_void,
        input_len: usize,
        output_names: *const *const c_char,
        output_len: usize,
        outputs: *mut *mut c_void,
    ) -> *mut c_void;

    struct OrtFns {
        _dll: WinDll,
        get_error_message: GetErrorMessageFn,
        release_status: ReleaseStatusFn,
        create_env: CreateEnvFn,
        release_env: ReleaseEnvFn,
        create_session_options: CreateSessionOptionsFn,
        release_session_options: ReleaseSessionOptionsFn,
        add_session_config_entry: AddSessionConfigEntryFn,
        append_ep: AppendEpFn,
        get_available_providers: GetAvailableProvidersFn,
        release_available_providers: ReleaseAvailableProvidersFn,
        create_session: CreateSessionFn,
        create_session_from_array: CreateSessionFromArrayFn,
        release_session: ReleaseSessionFn,
        create_cpu_memory_info: CreateCpuMemoryInfoFn,
        release_memory_info: ReleaseMemoryInfoFn,
        create_tensor_with_data: CreateTensorWithDataFn,
        get_tensor_mutable_data: GetTensorMutableDataFn,
        release_value: ReleaseValueFn,
        run: RunFn,
    }

    // SAFETY: ONNX Runtime C API function pointers are process-global immutable thread-safe entrypoints.
    unsafe impl Send for OrtFns {}
    unsafe impl Sync for OrtFns {}

    impl OrtFns {
        fn load(ort_dll_path: &Path) -> Result<Self> {
            let dll = WinDll::open(ort_dll_path, true).map_err(|code| {
                NpuError::RuntimeLoad(format!(
                    "failed to load {} (Win32 error {code})",
                    ort_dll_path.display()
                ))
            })?;
            let base_sym = dll
                .symbol(c"OrtGetApiBase")
                .ok_or_else(|| NpuError::RuntimeLoad("OrtGetApiBase export missing".into()))?;
            // SAFETY: matches ORT `OrtGetApiBase`.
            let get_base: GetApiBaseFn = unsafe { core::mem::transmute(base_sym) };
            let base = unsafe { get_base() };
            if base.is_null() {
                return Err(NpuError::RuntimeLoad("OrtGetApiBase returned null".into()));
            }
            let get_api = unsafe { (*base).get_api }
                .ok_or_else(|| NpuError::RuntimeLoad("OrtApiBase::GetApi is null".into()))?;
            let api = unsafe { get_api(ORT_API_VERSION) };
            if api.is_null() {
                return Err(NpuError::RuntimeLoad(format!(
                    "ORT API version {ORT_API_VERSION} unsupported by {}",
                    ort_dll_path.display()
                )));
            }

            unsafe fn slot<T: Copy>(api: *const *const c_void, idx: usize) -> Result<T> {
                let p = unsafe { *api.add(idx) };
                if p.is_null() {
                    return Err(NpuError::RuntimeLoad(format!("OrtApi slot {idx} is null")));
                }
                Ok(unsafe { core::mem::transmute_copy(&p) })
            }

            unsafe {
                Ok(Self {
                    _dll: dll,
                    get_error_message: slot(api, IDX_GET_ERROR_MESSAGE)?,
                    release_status: slot(api, IDX_RELEASE_STATUS)?,
                    create_env: slot(api, IDX_CREATE_ENV)?,
                    release_env: slot(api, IDX_RELEASE_ENV)?,
                    create_session_options: slot(api, IDX_CREATE_SESSION_OPTIONS)?,
                    release_session_options: slot(api, IDX_RELEASE_SESSION_OPTIONS)?,
                    add_session_config_entry: slot(api, IDX_ADD_SESSION_CONFIG_ENTRY)?,
                    append_ep: slot(api, IDX_SESSION_OPTIONS_APPEND_EP)?,
                    get_available_providers: slot(api, IDX_GET_AVAILABLE_PROVIDERS)?,
                    release_available_providers: slot(api, IDX_RELEASE_AVAILABLE_PROVIDERS)?,
                    create_session: slot(api, IDX_CREATE_SESSION)?,
                    create_session_from_array: slot(api, IDX_CREATE_SESSION_FROM_ARRAY)?,
                    release_session: slot(api, IDX_RELEASE_SESSION)?,
                    create_cpu_memory_info: slot(api, IDX_CREATE_CPU_MEMORY_INFO)?,
                    release_memory_info: slot(api, IDX_RELEASE_MEMORY_INFO)?,
                    create_tensor_with_data: slot(api, IDX_CREATE_TENSOR_WITH_DATA)?,
                    get_tensor_mutable_data: slot(api, IDX_GET_TENSOR_MUTABLE_DATA)?,
                    release_value: slot(api, IDX_RELEASE_VALUE)?,
                    run: slot(api, IDX_RUN)?,
                })
            }
        }

        fn check(&self, status: *mut c_void, context: &str) -> Result<()> {
            if status.is_null() {
                return Ok(());
            }
            let msg = unsafe {
                let cstr = (self.get_error_message)(status);
                let text = if cstr.is_null() {
                    "unknown ORT error".to_owned()
                } else {
                    CStr::from_ptr(cstr).to_string_lossy().into_owned()
                };
                (self.release_status)(status);
                text
            };
            Err(NpuError::ExecutionFailed(format!("{context}: {msg}")))
        }

        fn has_qnn_provider(&self) -> bool {
            let mut ptr: *mut *mut c_char = core::ptr::null_mut();
            let mut len: c_int = 0;
            let st = unsafe { (self.get_available_providers)(&raw mut ptr, &raw mut len) };
            if !st.is_null() {
                unsafe { (self.release_status)(st) };
                return false;
            }
            let mut found = false;
            if !ptr.is_null() && len > 0 {
                for i in 0..(len as usize) {
                    let s = unsafe { *ptr.add(i) };
                    if !s.is_null() {
                        let name = unsafe { CStr::from_ptr(s) }.to_string_lossy();
                        if name == "QNNExecutionProvider" {
                            found = true;
                            break;
                        }
                    }
                }
                let rel = unsafe { (self.release_available_providers)(ptr, len) };
                if !rel.is_null() {
                    unsafe { (self.release_status)(rel) };
                }
            }
            found
        }
    }

    struct OrtSessionHandle {
        fns: Arc<OrtFns>,
        session: *mut c_void,
    }

    unsafe impl Send for OrtSessionHandle {}
    unsafe impl Sync for OrtSessionHandle {}

    impl Drop for OrtSessionHandle {
        fn drop(&mut self) {
            if !self.session.is_null() {
                unsafe { (self.fns.release_session)(self.session) };
            }
        }
    }

    struct OrtContextGuard {
        fns: Arc<OrtFns>,
        env: *mut c_void,
        mem_info: *mut c_void,
    }

    unsafe impl Send for OrtContextGuard {}
    unsafe impl Sync for OrtContextGuard {}

    impl Drop for OrtContextGuard {
        fn drop(&mut self) {
            if !self.mem_info.is_null() {
                unsafe { (self.fns.release_memory_info)(self.mem_info) };
            }
            if !self.env.is_null() {
                unsafe { (self.fns.release_env)(self.env) };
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

    /// Discover an ORT DLL with QNN Execution Provider support alongside `qnn_htp_dll` or system DriverStore.
    pub fn discover_ort_qnn_dll(qnn_htp_dll: Option<&Path>) -> Option<PathBuf> {
        let mut candidates = Vec::new();
        if let Ok(p) = std::env::var("ORT_DYLIB_PATH")
            && !p.is_empty()
        {
            candidates.push(PathBuf::from(p));
        }
        if let Some(qnn_path) = qnn_htp_dll
            && let Some(dir) = qnn_path.parent()
        {
            for name in ["ps-onnxruntime.dll", "onnxruntime.dll"] {
                let p = dir.join(name);
                if p.is_file() {
                    candidates.push(p);
                }
            }
        }
        let driver_repo = PathBuf::from(r"C:\Windows\System32\DriverStore\FileRepository");
        if let Ok(entries) = std::fs::read_dir(&driver_repo) {
            let mut dirs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.is_dir()
                        && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                            let l = n.to_ascii_lowercase();
                            l.starts_with("microsofteffectpack") || l.starts_with("qcnspmcdm")
                        })
                })
                .collect();
            dirs.sort();
            for dir in dirs {
                for name in ["ps-onnxruntime.dll", "onnxruntime.dll"] {
                    let p = dir.join(name);
                    if p.is_file() {
                        candidates.push(p);
                    }
                }
            }
        }
        candidates.into_iter().find(|p| p.is_file())
    }

    /// Live Qualcomm Hexagon HTP GEMM executor backed by ONNX Runtime QNN Execution Provider
    /// (`session.disable_cpu_ep_fallback=1`, `enable_htp_fp16_precision=1`, `htp_performance_mode=burst`).
    ///
    /// Note: Field order is load-bearing — `sessions` must drop BEFORE `ctx` (`OrtEnv`)!
    pub struct OrtQnnHtpExecutor {
        sessions: Mutex<HashMap<SessionKey, Arc<OrtSessionHandle>>>,
        ctx: Arc<OrtContextGuard>,
        fns: Arc<OrtFns>,
        qnn_htp_dll_c: CString,
        cache_dir: PathBuf,
    }

    static SHARED_ORT_FNS: std::sync::OnceLock<Arc<OrtFns>> = std::sync::OnceLock::new();
    static SHARED_ORT_CTX: std::sync::OnceLock<Arc<OrtContextGuard>> = std::sync::OnceLock::new();

    impl OrtQnnHtpExecutor {
        pub fn try_new(qnn_htp_dll: &Path, cache_dir: Option<PathBuf>) -> Result<Self> {
            let fns = if let Some(existing) = SHARED_ORT_FNS.get() {
                Arc::clone(existing)
            } else {
                let ort_dll = discover_ort_qnn_dll(Some(qnn_htp_dll)).ok_or_else(|| {
                    NpuError::RuntimeLoad(
                        "no ONNX Runtime DLL with QNN EP found alongside QnnHtp.dll".into(),
                    )
                })?;
                let loaded = Arc::new(OrtFns::load(&ort_dll)?);
                if !loaded.has_qnn_provider() {
                    return Err(NpuError::RuntimeLoad(format!(
                        "{} does not expose QNNExecutionProvider",
                        ort_dll.display()
                    )));
                }
                let _ = SHARED_ORT_FNS.set(Arc::clone(&loaded));
                Arc::clone(SHARED_ORT_FNS.get().unwrap_or(&loaded))
            };

            let ctx = if let Some(existing) = SHARED_ORT_CTX.get() {
                Arc::clone(existing)
            } else {
                let mut env: *mut c_void = core::ptr::null_mut();
                let st = unsafe {
                    (fns.create_env)(ORT_LOGGING_LEVEL_FATAL, c"dubu-qnn".as_ptr(), &raw mut env)
                };
                fns.check(st, "OrtCreateEnv")?;

                let mut mem_info: *mut c_void = core::ptr::null_mut();
                let st2 = unsafe {
                    (fns.create_cpu_memory_info)(
                        ORT_ARENA_ALLOCATOR,
                        ORT_MEM_TYPE_DEFAULT,
                        &raw mut mem_info,
                    )
                };
                if let Err(e) = fns.check(st2, "OrtCreateCpuMemoryInfo") {
                    if !env.is_null() {
                        unsafe { (fns.release_env)(env) };
                    }
                    return Err(e);
                }
                let guard = Arc::new(OrtContextGuard {
                    fns: Arc::clone(&fns),
                    env,
                    mem_info,
                });
                let _ = SHARED_ORT_CTX.set(Arc::clone(&guard));
                Arc::clone(SHARED_ORT_CTX.get().unwrap_or(&guard))
            };

            let qnn_htp_dll_c = CString::new(qnn_htp_dll.to_string_lossy().as_bytes())
                .map_err(|_| NpuError::RuntimeLoad("invalid QnnHtp.dll path".into()))?;
            let resolved_cache = cache_dir.unwrap_or_else(NpuArtifactCache::default_cache_dir);

            Ok(Self {
                sessions: Mutex::new(HashMap::new()),
                ctx,
                fns,
                qnn_htp_dll_c,
                cache_dir: resolved_cache,
            })
        }

        fn select_m_bucket(m: usize) -> usize {
            QNN_MATMUL_BUCKETS
                .iter()
                .copied()
                .find(|&b| b >= m)
                .unwrap_or(256)
        }

        fn context_cache_path(&self, key: SessionKey) -> PathBuf {
            let tag = if key.dual { "dual" } else { "mm" };
            self.cache_dir
                .join(format!("qnn_{tag}_m{}_k{}_n{}.onnx", key.m, key.k, key.n))
        }

        fn create_session_options(&self, ctx_file: Option<&Path>) -> Result<*mut c_void> {
            let mut so: *mut c_void = core::ptr::null_mut();
            let st = unsafe { (self.fns.create_session_options)(&raw mut so) };
            self.fns.check(st, "CreateSessionOptions")?;

            let add_cfg = |k: &CStr, v: &CStr| -> Result<()> {
                let st = unsafe { (self.fns.add_session_config_entry)(so, k.as_ptr(), v.as_ptr()) };
                self.fns.check(st, "AddSessionConfigEntry")
            };

            if let Err(e) = add_cfg(c"session.disable_cpu_ep_fallback", c"1") {
                unsafe { (self.fns.release_session_options)(so) };
                return Err(e);
            }
            if let Some(path) = ctx_file {
                let path_c = CString::new(path.to_string_lossy().as_bytes())
                    .map_err(|_| NpuError::CacheError("invalid context cache path".into()))?;
                let res = add_cfg(c"ep.context_enable", c"1")
                    .and_then(|()| add_cfg(c"ep.context_embed_mode", c"1"))
                    .and_then(|()| add_cfg(c"ep.context_file_path", &path_c));
                if let Err(e) = res {
                    unsafe { (self.fns.release_session_options)(so) };
                    return Err(e);
                }
            }

            let keys_shm = [
                c"backend_path".as_ptr(),
                c"htp_performance_mode".as_ptr(),
                c"htp_graph_finalization_optimization_mode".as_ptr(),
                c"enable_htp_fp16_precision".as_ptr(),
                c"vtcm_mb".as_ptr(),
                c"rpc_control_latency".as_ptr(),
                c"enable_htp_shared_memory_allocator".as_ptr(),
            ];
            let vals_shm = [
                self.qnn_htp_dll_c.as_ptr(),
                c"burst".as_ptr(),
                c"2".as_ptr(),
                c"1".as_ptr(),
                c"8".as_ptr(),
                c"10".as_ptr(),
                c"1".as_ptr(),
            ];
            let mut st_ep = unsafe {
                (self.fns.append_ep)(
                    so,
                    c"QNN".as_ptr(),
                    keys_shm.as_ptr(),
                    vals_shm.as_ptr(),
                    keys_shm.len(),
                )
            };
            if self
                .fns
                .check(st_ep, "SessionOptionsAppendExecutionProvider(QNN+SHM)")
                .is_err()
            {
                st_ep = unsafe {
                    (self.fns.append_ep)(
                        so,
                        c"QNN".as_ptr(),
                        keys_shm.as_ptr(),
                        vals_shm.as_ptr(),
                        keys_shm.len() - 1,
                    )
                };
            }
            if let Err(e) = self
                .fns
                .check(st_ep, "SessionOptionsAppendExecutionProvider(QNN)")
            {
                unsafe { (self.fns.release_session_options)(so) };
                return Err(e);
            }
            Ok(so)
        }

        fn get_or_compile_session(&self, key: SessionKey) -> Result<Arc<OrtSessionHandle>> {
            {
                let guard = self.sessions.lock().unwrap();
                if let Some(s) = guard.get(&key) {
                    return Ok(Arc::clone(s));
                }
            }

            let ctx_path = self.context_cache_path(key);
            if ctx_path.is_file()
                && let Ok(so) = self.create_session_options(None)
            {
                let wide: Vec<u16> = OsStr::new(&ctx_path)
                    .encode_wide()
                    .chain(core::iter::once(0))
                    .collect();
                let mut sess: *mut c_void = core::ptr::null_mut();
                let st = unsafe {
                    (self.fns.create_session)(self.ctx.env, wide.as_ptr(), so, &raw mut sess)
                };
                unsafe { (self.fns.release_session_options)(so) };
                if self.fns.check(st, "CreateSession(cached QNN ctx)").is_ok() && !sess.is_null() {
                    let handle = Arc::new(OrtSessionHandle {
                        fns: Arc::clone(&self.fns),
                        session: sess,
                    });
                    let mut guard = self.sessions.lock().unwrap();
                    let entry = guard.entry(key).or_insert_with(|| Arc::clone(&handle));
                    return Ok(Arc::clone(entry));
                }
                let _ = std::fs::remove_file(&ctx_path);
            }

            let _ = std::fs::create_dir_all(&self.cache_dir);
            let model_bytes = if key.dual {
                build_fp16_dual_matmul_model(key.m, key.k, key.n)
            } else {
                build_fp16_matmul_model(key.m, key.k, key.n)
            };

            let so = self.create_session_options(Some(&ctx_path))?;
            let mut sess: *mut c_void = core::ptr::null_mut();
            let st = unsafe {
                (self.fns.create_session_from_array)(
                    self.ctx.env,
                    model_bytes.as_ptr().cast(),
                    model_bytes.len(),
                    so,
                    &raw mut sess,
                )
            };
            unsafe { (self.fns.release_session_options)(so) };
            self.fns.check(st, "CreateSessionFromArray(QNN HTP)")?;
            if sess.is_null() {
                return Err(NpuError::CompileFailed(
                    "ORT QNN returned null session handle".into(),
                ));
            }
            let handle = Arc::new(OrtSessionHandle {
                fns: Arc::clone(&self.fns),
                session: sess,
            });
            let mut guard = self.sessions.lock().unwrap();
            let entry = guard.entry(key).or_insert_with(|| Arc::clone(&handle));
            Ok(Arc::clone(entry))
        }

        fn make_f16_tensor(&self, data: &[u16], dims: &[i64; 2]) -> Result<*mut c_void> {
            let mut val: *mut c_void = core::ptr::null_mut();
            let st = unsafe {
                (self.fns.create_tensor_with_data)(
                    self.ctx.mem_info,
                    data.as_ptr() as *mut c_void,
                    core::mem::size_of_val(data),
                    dims.as_ptr(),
                    dims.len(),
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                    &raw mut val,
                )
            };
            self.fns.check(st, "CreateTensorWithDataAsOrtValue")?;
            Ok(val)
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

            let x_val = self.make_f16_tensor(x_slice, &[bucket_m as i64, k as i64])?;
            let w_val = match self.make_f16_tensor(&w_kn_f16[..k * n], &[k as i64, n as i64]) {
                Ok(v) => v,
                Err(e) => {
                    unsafe { (self.fns.release_value)(x_val) };
                    return Err(e);
                }
            };

            let in_names = [c"X".as_ptr(), c"W".as_ptr()];
            let in_vals = [x_val.cast_const(), w_val.cast_const()];
            let out_names = [c"Y".as_ptr()];
            let mut out_vals: [*mut c_void; 1] = [core::ptr::null_mut()];
            let st = unsafe {
                (self.fns.run)(
                    sess.session,
                    core::ptr::null(),
                    in_names.as_ptr(),
                    in_vals.as_ptr(),
                    2,
                    out_names.as_ptr(),
                    1,
                    out_vals.as_mut_ptr(),
                )
            };
            unsafe {
                (self.fns.release_value)(x_val);
                (self.fns.release_value)(w_val);
            }
            if let Err(e) = self.fns.check(st, "OrtRun(QNN MatMul)") {
                if !out_vals[0].is_null() {
                    unsafe { (self.fns.release_value)(out_vals[0]) };
                }
                return Err(e);
            }

            let mut data_ptr: *mut c_void = core::ptr::null_mut();
            let st_ptr =
                unsafe { (self.fns.get_tensor_mutable_data)(out_vals[0], &raw mut data_ptr) };
            let res = if let Err(e) = self.fns.check(st_ptr, "GetTensorMutableData") {
                Err(e)
            } else if data_ptr.is_null() {
                Err(NpuError::ExecutionFailed(
                    "null output tensor pointer".into(),
                ))
            } else {
                let slice = unsafe { core::slice::from_raw_parts(data_ptr.cast::<u16>(), m * n) };
                Ok(slice.to_vec())
            };
            unsafe { (self.fns.release_value)(out_vals[0]) };
            res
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

            let x_val = self.make_f16_tensor(x_slice, &[bucket_m as i64, k as i64])?;
            let w0_val = match self.make_f16_tensor(&w0_kn_f16[..k * n], &[k as i64, n as i64]) {
                Ok(v) => v,
                Err(e) => {
                    unsafe { (self.fns.release_value)(x_val) };
                    return Err(e);
                }
            };
            let w1_val = match self.make_f16_tensor(&w1_kn_f16[..k * n], &[k as i64, n as i64]) {
                Ok(v) => v,
                Err(e) => {
                    unsafe {
                        (self.fns.release_value)(x_val);
                        (self.fns.release_value)(w0_val);
                    }
                    return Err(e);
                }
            };

            let in_names = [c"X".as_ptr(), c"W0".as_ptr(), c"W1".as_ptr()];
            let in_vals = [x_val.cast_const(), w0_val.cast_const(), w1_val.cast_const()];
            let out_names = [c"Y0".as_ptr(), c"Y1".as_ptr()];
            let mut out_vals: [*mut c_void; 2] = [core::ptr::null_mut(), core::ptr::null_mut()];
            let st = unsafe {
                (self.fns.run)(
                    sess.session,
                    core::ptr::null(),
                    in_names.as_ptr(),
                    in_vals.as_ptr(),
                    3,
                    out_names.as_ptr(),
                    2,
                    out_vals.as_mut_ptr(),
                )
            };
            unsafe {
                (self.fns.release_value)(x_val);
                (self.fns.release_value)(w0_val);
                (self.fns.release_value)(w1_val);
            }
            if let Err(e) = self.fns.check(st, "OrtRun(QNN DualMatMul)") {
                for ov in out_vals {
                    if !ov.is_null() {
                        unsafe { (self.fns.release_value)(ov) };
                    }
                }
                return Err(e);
            }

            let mut p0: *mut c_void = core::ptr::null_mut();
            let mut p1: *mut c_void = core::ptr::null_mut();
            let st0 = unsafe { (self.fns.get_tensor_mutable_data)(out_vals[0], &raw mut p0) };
            let st1 = unsafe { (self.fns.get_tensor_mutable_data)(out_vals[1], &raw mut p1) };
            let res = match (
                self.fns.check(st0, "GetTensorMutableData(Y0)"),
                self.fns.check(st1, "GetTensorMutableData(Y1)"),
            ) {
                (Ok(()), Ok(())) if !p0.is_null() && !p1.is_null() => {
                    let s0 = unsafe { core::slice::from_raw_parts(p0.cast::<u16>(), m * n) };
                    let s1 = unsafe { core::slice::from_raw_parts(p1.cast::<u16>(), m * n) };
                    Ok((s0.to_vec(), s1.to_vec()))
                }
                (Err(e), _) | (_, Err(e)) => Err(e),
                _ => Err(NpuError::ExecutionFailed("null dual output tensor".into())),
            };
            for ov in out_vals {
                if !ov.is_null() {
                    unsafe { (self.fns.release_value)(ov) };
                }
            }
            res
        }

        /// Execute `out_f16[m, n] = x_f16[m, k] * w_kn_f16[k, n]`, tiling `M > 256` and `K/N > 5376`
        /// onto canonical VTCM-friendly tiles.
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
                    "QNN f16 input len mismatch for [{m}x{k}x{n}]"
                )));
            }
            if m == 0 || k == 0 || n == 0 {
                return Ok(Vec::new());
            }

            if k <= QNN_MAX_DIRECT_DIM && n <= QNN_MAX_DIRECT_DIM {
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

            // Tile large K and/or N onto canonical `QNN_TILE_DIM` (4096) tiles so arbitrary
            // wide FFNs (e.g. 5376 x 21504) reuse one cached compiled graph!
            let k_tile = if k <= QNN_MAX_DIRECT_DIM {
                k
            } else {
                QNN_TILE_DIM
            };
            let n_tile = if n <= QNN_MAX_DIRECT_DIM {
                n
            } else {
                QNN_TILE_DIM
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
                        // Pack X[m0..m0+cm, k0..k0+ck] -> [cm, k_tile]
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
                        // Pack W[k0..k0+ck, n0..n0+cn] -> [k_tile, n_tile]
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

    impl NpuGemmExecutor for OrtQnnHtpExecutor {
        fn name(&self) -> &'static str {
            "qualcomm-qnn-htp-ort"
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
            if batch <= 256 && cols <= QNN_MAX_DIRECT_DIM && rows <= QNN_MAX_DIRECT_DIM {
                if x_f32.len() < batch * cols
                    || w0_kn_f16.len() < cols * rows
                    || w1_kn_f16.len() < cols * rows
                {
                    return Err(NpuError::ShapeMismatch(
                        "dual QNN GEMM buffer too small".into(),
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
            // Dequantize [rows (N), cols (K)] into transposed [K, N] FP16 for X[M, K] * W_kn[K, N].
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
    use dubu_core::{quantize_q4_0_row, quantize_q8_0_row, repack_q4_0, repack_q8_0};

    #[test]
    fn qnn_bucket_selection_and_packing() {
        assert_eq!(select_static_bucket(1), Some(1));
        assert_eq!(select_static_bucket(64), Some(64));
        assert_eq!(select_static_bucket(100), Some(128));
        assert_eq!(select_static_bucket(512), None);

        let src: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.125).collect();
        let raw_q8 = quantize_q8_0_row(&src).unwrap();
        let rep_q8 = repack_q8_0(&raw_q8, 1, 64).unwrap();
        let packed_w8 = pack_q8_0_for_qnn(
            &rep_q8.qs,
            &rep_q8.scales,
            1,
            64,
            16,
            rep_q8.scales_per_row_u32,
        )
        .unwrap();
        assert_eq!(packed_w8.weights_i8.len(), 64);
        assert_eq!(packed_w8.block_scales_f32.len(), 2);

        let raw_q4 = quantize_q4_0_row(&src).unwrap();
        let rep_q4 = repack_q4_0(&raw_q4, 1, 64).unwrap();
        let packed_w4 =
            pack_q4_0_for_qnn(&rep_q4.qs, &rep_q4.scales, 1, 64, rep_q4.scales_per_row_u32)
                .unwrap();
        assert_eq!(packed_w4.nibbles_u8.len(), 32);
        assert_eq!(packed_w4.block_scales_f32.len(), 2);
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn live_windows_qnn_htp_provider_and_fp16_gemm_parity() {
        use crate::backend::NpuGemmExecutor;
        let Some(cap) = crate::probe::probe_all_npus()
            .into_iter()
            .find(|c| c.available && c.vendor == dubu_core::NpuVendor::QualcommHexagon)
        else {
            return;
        };
        let qnn_path = cap.runtime_path.as_ref().expect("QnnHtp.dll path");
        let info = query_qnn_provider_info(qnn_path).expect("query_qnn_provider_info");
        assert_eq!(info.backend_id, 6);
        assert_eq!(info.provider_name, "HTP_QTI_AISW");
        assert_eq!(info.core_api_version.0, 2);

        let cache_dir = std::env::temp_dir().join("dubu_qnn_ort_unit_test");
        let _ = std::fs::remove_dir_all(&cache_dir);
        let exec = windows_ort_qnn::OrtQnnHtpExecutor::try_new(qnn_path, Some(cache_dir.clone()))
            .expect("OrtQnnHtpExecutor::try_new");

        // Asymmetric non-square matrix [48 x 64 x 96] to validate bucket padding & transpose convention.
        let (m, k, n) = (48usize, 64usize, 96usize);
        let x_f32: Vec<f32> = (0..m * k)
            .map(|i| (((i * 7) % 29) as f32 - 14.0) * 0.03)
            .collect();
        let w_kn_f32: Vec<f32> = (0..k * n)
            .map(|i| (((i * 11) % 31) as f32 - 15.0) * 0.025)
            .collect();
        let w_kn_f16: Vec<u16> = w_kn_f32
            .iter()
            .map(|&v| dubu_core::f32_to_f16_bits(v))
            .collect();

        let got = exec
            .gemm_f32_with_f16_weights(&x_f32, &w_kn_f16, m, k, n)
            .expect("Hexagon HTP FP16 GEMM");
        assert_eq!(got.len(), m * n);

        let mut max_err = 0.0f32;
        for row in 0..m {
            for col in 0..n {
                let expected: f32 = (0..k)
                    .map(|kk| x_f32[row * k + kk] * w_kn_f32[kk * n + col])
                    .sum();
                let diff = (got[row * n + col] - expected).abs();
                if diff > max_err {
                    max_err = diff;
                }
            }
        }
        assert!(max_err < 1e-2, "Hexagon HTP FP16 GEMM max_err={max_err}");

        // Verify persistent context cache was created on disk and reloads cleanly on a fresh executor.
        assert!(cache_dir.join("qnn_mm_m64_k64_n96.onnx").is_file());
        let exec2 = windows_ort_qnn::OrtQnnHtpExecutor::try_new(qnn_path, Some(cache_dir.clone()))
            .expect("reload executor");
        let got2 = exec2
            .gemm_f32_with_f16_weights(&x_f32, &w_kn_f16, m, k, n)
            .expect("cached QNN ctx reload");
        assert_eq!(got, got2);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }
}
