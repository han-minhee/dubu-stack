mod exec;
mod gemm_impl;

pub use exec::OrtQnnHtpExecutor;

use std::collections::{HashMap, VecDeque};
use std::ffi::{CStr, CString, OsStr, c_char, c_int, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

use dubu_core::core::{DType, f16_bits_to_f32, f32_to_f16_bits};
use half::{f16, slice::HalfFloatSliceExt};
use rayon::prelude::*;

use super::{
    QnnSessionKey as SessionKey, QnnSessionKind as SessionKind, QnnVtcmBudget,
    dequant_q4_packed_to_f16_kn, dequant_q8_to_f16_kn, make_q4_zero_points,
    pack_w8_weights_per_channel_kn, quant_graphs_enabled, quantize_activations_per_row_i8,
};
use crate::npu::backend::GemmExecutor;
use crate::npu::backend::qnn_htp::detect_htp_arch;
use crate::npu::cache::ArtifactCache;
use crate::npu::error::{NpuError, Result};
use crate::npu::onnx_proto::{
    build_fp16_dual_matmul_model, build_fp16_matmul_model, build_matmul_nbits_model,
    build_w8a8_matmul_model,
};
use crate::npu::win_dll::WinDll;

const ORT_API_VERSION: u32 = 22;
const ORT_LOGGING_LEVEL_FATAL: c_int = 4;
const ORT_DEVICE_ALLOCATOR: c_int = 0;
const ORT_ARENA_ALLOCATOR: c_int = 1;
const ORT_MEM_TYPE_DEFAULT: c_int = 0;
const ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: c_int = 2;
const ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: c_int = 3;
const ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: c_int = 10;

// Exact 0-based `struct OrtApi` v22 function table indices verified against onnxruntime_c_api.h v1.22.0.
const IDX_GET_ERROR_MESSAGE: usize = 2;
const IDX_CREATE_ENV: usize = 3;
const IDX_CREATE_SESSION: usize = 7;
const IDX_CREATE_SESSION_FROM_ARRAY: usize = 8;
const IDX_RUN: usize = 9;
const IDX_CREATE_SESSION_OPTIONS: usize = 10;
const IDX_CREATE_TENSOR_AS_ORT_VALUE: usize = 48;
const IDX_CREATE_TENSOR_WITH_DATA: usize = 49;
const IDX_GET_TENSOR_MUTABLE_DATA: usize = 51;
const IDX_CREATE_MEMORY_INFO: usize = 68;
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
const IDX_CREATE_ALLOCATOR: usize = 131;
const IDX_RELEASE_ALLOCATOR: usize = 132;
const IDX_SESSION_OPTIONS_APPEND_EP: usize = 216;

/// Static M-buckets compiled for Hexagon HTP (512 unlocks 9.6 TFLOPS on V81 Dual-HMX).
const QNN_MATMUL_BUCKETS: &[usize] = &[32, 64, 128, 256, 512];
const QNN_MAX_M_BUCKET: usize = 512;

/// Canonical tile cap; the active tile size is derived dynamically from the resolved VTCM
/// budget (`QnnVtcmBudget`), never from a hard-coded 8 MiB assumption.
const QNN_VTCM_TILE_CAP: usize = super::QNN_VTCM_TILE_MAX_DIM;

/// Explicit HTP provider option tier captured for determinism diagnostics.
/// Bit 0: Tier 1 (`vtcm_mb=0`, `htp_arch`, `spill_fill_buffer=1`) succeeded.
/// Bit 1: Tier 2 (`vtcm_mb=8`) fallback succeeded.
const HTP_TIER_FULL_V81: u8 = 1;
const HTP_TIER_LEGACY_VTCM8: u8 = 2;
const HTP_TIER_LEGACY_NOSHM: u8 = 3;

/// Bounded shared-memory weight tile cache (512 MiB cap, FIFO eviction).
const SHARED_WEIGHT_CACHE_MAX_BYTES: usize = 512 * 1024 * 1024;
const SHARED_WEIGHT_CACHE_MAX_ENTRIES: usize = 64;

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
type CreateMemoryInfoFn = unsafe extern "system" fn(
    name: *const c_char,
    alloc_type: c_int,
    id: c_int,
    mem_type: c_int,
    out: *mut *mut c_void,
) -> *mut c_void;
type CreateCpuMemoryInfoFn = unsafe extern "system" fn(
    alloc_type: c_int,
    mem_type: c_int,
    out: *mut *mut c_void,
) -> *mut c_void;
type ReleaseMemoryInfoFn = unsafe extern "system" fn(info: *mut c_void);
type CreateAllocatorFn = unsafe extern "system" fn(
    session: *const c_void,
    mem_info: *const c_void,
    out: *mut *mut c_void,
) -> *mut c_void;
type ReleaseAllocatorFn = unsafe extern "system" fn(allocator: *mut c_void);
type CreateTensorAsOrtValueFn = unsafe extern "system" fn(
    allocator: *mut c_void,
    shape: *const i64,
    shape_len: usize,
    elem_type: c_int,
    out: *mut *mut c_void,
) -> *mut c_void;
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
    create_memory_info: CreateMemoryInfoFn,
    create_cpu_memory_info: CreateCpuMemoryInfoFn,
    release_memory_info: ReleaseMemoryInfoFn,
    create_allocator: CreateAllocatorFn,
    release_allocator: ReleaseAllocatorFn,
    create_tensor_as_ort_value: CreateTensorAsOrtValueFn,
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
                create_memory_info: slot(api, IDX_CREATE_MEMORY_INFO)?,
                create_cpu_memory_info: slot(api, IDX_CREATE_CPU_MEMORY_INFO)?,
                release_memory_info: slot(api, IDX_RELEASE_MEMORY_INFO)?,
                create_allocator: slot(api, IDX_CREATE_ALLOCATOR)?,
                release_allocator: slot(api, IDX_RELEASE_ALLOCATOR)?,
                create_tensor_as_ort_value: slot(api, IDX_CREATE_TENSOR_AS_ORT_VALUE)?,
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

/// Reusable `QnnHtpShared` FastRPC shared-memory I/O buffers attached to a session.
/// Field drop order: `SharedTensor`s drop before `_pool`, before the session itself.
struct SessionIoScratch {
    x: SharedTensor,
    y0: SharedTensor,
    y1: Option<SharedTensor>,
}

struct OrtSessionHandle {
    session: *mut c_void,
    fns: Arc<OrtFns>,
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

/// Process-local `QnnHtpShared` `OrtAllocator` anchored to a live QNN session.
/// Field drop order is load-bearing: `allocator` drops before `mem_info` before `_anchor_session`.
struct SharedMemPool {
    allocator: *mut c_void,
    mem_info: *mut c_void,
    _anchor_session: Arc<OrtSessionHandle>,
    fns: Arc<OrtFns>,
    /// Serializes `QnnHtpShared` `CreateTensorAsOrtValue` / `ReleaseValue` calls: the FastRPC
    /// shared-memory allocator is shared by all sessions on the executor and its backing
    /// bookkeeping is not documented as thread-safe.
    alloc_guard: Mutex<()>,
}

unsafe impl Send for SharedMemPool {}
unsafe impl Sync for SharedMemPool {}

impl Drop for SharedMemPool {
    fn drop(&mut self) {
        if !self.allocator.is_null() {
            unsafe { (self.fns.release_allocator)(self.allocator) };
        }
        if !self.mem_info.is_null() {
            unsafe { (self.fns.release_memory_info)(self.mem_info) };
        }
    }
}

/// Zero-copy FastRPC shared-memory FP16 `OrtValue` allocated via `QnnHtpShared`.
/// Field drop order: `val` is released in `Drop::drop` BEFORE `_pool` drops!
struct SharedTensor {
    val: *mut c_void,
    data: *mut u16,
    len: usize,
    _pool: Arc<SharedMemPool>,
}

unsafe impl Send for SharedTensor {}
unsafe impl Sync for SharedTensor {}

impl SharedTensor {
    fn alloc_f16(pool: &Arc<SharedMemPool>, rows: usize, cols: usize) -> Result<Self> {
        let alloc = pool.alloc_guard.lock().unwrap_or_else(|e| e.into_inner());
        let dims = [rows as i64, cols as i64];
        let mut val: *mut c_void = core::ptr::null_mut();
        let st = unsafe {
            (pool.fns.create_tensor_as_ort_value)(
                pool.allocator,
                dims.as_ptr(),
                dims.len(),
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                &raw mut val,
            )
        };
        pool.fns.check(st, "CreateTensorAsOrtValue(QnnHtpShared)")?;
        let mut data_ptr: *mut c_void = core::ptr::null_mut();
        let st_ptr = unsafe { (pool.fns.get_tensor_mutable_data)(val, &raw mut data_ptr) };
        if let Err(e) = pool.fns.check(st_ptr, "GetTensorMutableData(QnnHtpShared)") {
            unsafe { (pool.fns.release_value)(val) };
            return Err(e);
        }
        if data_ptr.is_null() {
            unsafe { (pool.fns.release_value)(val) };
            return Err(NpuError::ExecutionFailed(
                "QnnHtpShared tensor returned null data pointer".into(),
            ));
        }
        drop(alloc);
        Ok(Self {
            val,
            data: data_ptr.cast::<u16>(),
            len: rows * cols,
            _pool: Arc::clone(pool),
        })
    }

    fn as_slice(&self) -> &[u16] {
        // SAFETY: `self.data` is valid for `self.len` u16 elements while `self.val` is alive.
        unsafe { core::slice::from_raw_parts(self.data, self.len) }
    }

    fn as_mut_slice(&mut self) -> &mut [u16] {
        // SAFETY: exclusive `&mut self` guarantees unique access to the backing shared buffer.
        unsafe { core::slice::from_raw_parts_mut(self.data, self.len) }
    }
}

impl Drop for SharedTensor {
    fn drop(&mut self) {
        if !self.val.is_null() {
            let _alloc = self
                ._pool
                .alloc_guard
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            unsafe { (self._pool.fns.release_value)(self.val) };
        }
    }
}

struct OrtValueGuard<'a> {
    val: *mut c_void,
    fns: &'a OrtFns,
}

impl Drop for OrtValueGuard<'_> {
    fn drop(&mut self) {
        if !self.val.is_null() {
            unsafe { (self.fns.release_value)(self.val) };
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct WeightTileCacheKey {
    k: usize,
    n: usize,
    tile_k: usize,
    tile_n: usize,
    fingerprint: u64,
}

struct CachedWeightTiles {
    tiles: Vec<Arc<SharedTensor>>,
    bytes: usize,
}

struct SharedWeightCache {
    map: HashMap<WeightTileCacheKey, Arc<CachedWeightTiles>>,
    order: VecDeque<WeightTileCacheKey>,
    total_bytes: usize,
}

impl SharedWeightCache {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            total_bytes: 0,
        }
    }

    fn get(&self, key: &WeightTileCacheKey) -> Option<Arc<CachedWeightTiles>> {
        self.map.get(key).map(Arc::clone)
    }

    fn insert(&mut self, key: WeightTileCacheKey, val: Arc<CachedWeightTiles>) {
        if self.map.contains_key(&key) {
            return;
        }
        let max_bytes =
            crate::npu::backend::max_npu_ram_bytes_hint().min(SHARED_WEIGHT_CACHE_MAX_BYTES * 4);
        let entry_bytes = val.bytes;
        while (self.total_bytes + entry_bytes > max_bytes
            || self.order.len() >= SHARED_WEIGHT_CACHE_MAX_ENTRIES)
            && let Some(old_key) = self.order.pop_front()
        {
            if let Some(old) = self.map.remove(&old_key) {
                self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
            }
        }
        if entry_bytes <= max_bytes {
            self.total_bytes += entry_bytes;
            self.order.push_back(key);
            self.map.insert(key, val);
        }
    }

    fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
        self.total_bytes = 0;
    }
}

/// Fast 16-sample content fingerprint to make pointer-keyed weight tile caching ABA-safe.
fn weight_content_fingerprint(w: &[u16]) -> u64 {
    let len = w.len();
    let mut h: u64 = (len as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    if len == 0 {
        return h;
    }
    let step = (len / 16).max(1);
    for i in 0..16 {
        let idx = (i * step).min(len - 1);
        h ^= (w[idx] as u64).wrapping_add(0x517C_C1B7_2722_0A95);
        h = h.rotate_left(13).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    h ^= w[len - 1] as u64;
    h ^ (h >> 31)
}

#[inline]
fn f32_to_f16_bits_slice(src: &[f32], dst: &mut [u16]) {
    debug_assert_eq!(src.len(), dst.len());
    // SAFETY: `half::f16` is `#[repr(transparent)]` over `u16` with identical alignment.
    let dst_f16 =
        unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<f16>(), dst.len()) };
    if src.len() >= 65_536 {
        dst_f16
            .par_chunks_mut(16_384)
            .zip(src.par_chunks(16_384))
            .for_each(|(d, s)| d.convert_from_f32_slice(s));
    } else {
        dst_f16.convert_from_f32_slice(src);
    }
}

#[inline]
fn f16_bits_to_f32_slice(src: &[u16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    // SAFETY: `half::f16` is `#[repr(transparent)]` over `u16`.
    let src_f16 = unsafe { core::slice::from_raw_parts(src.as_ptr().cast::<f16>(), src.len()) };
    if src.len() >= 65_536 {
        dst.par_chunks_mut(16_384)
            .zip(src_f16.par_chunks(16_384))
            .for_each(|(d, s)| s.convert_to_f32_slice(d));
    } else {
        src_f16.convert_to_f32_slice(dst);
    }
}

#[inline]
fn accum_f16_tile_into_f32(
    tile_f16: &[u16],
    tile_stride: usize,
    acc_f32: &mut [f32],
    acc_stride: usize,
    m0: usize,
    n0: usize,
    cm: usize,
    cn: usize,
    tmp_row: &mut [f32],
) {
    let row_buf = &mut tmp_row[..cn];
    for r in 0..cm {
        let src = &tile_f16[r * tile_stride..r * tile_stride + cn];
        f16_bits_to_f32_slice(src, row_buf);
        let dst = &mut acc_f32[(m0 + r) * acc_stride + n0..(m0 + r) * acc_stride + n0 + cn];
        for (d, &s) in dst.iter_mut().zip(row_buf.iter()) {
            *d += s;
        }
    }
}

/// Discover an ORT DLL with QNN Execution Provider support alongside `qnn_htp_dll` or system DriverStore.
pub fn discover_ort_qnn_dll(qnn_htp_dll: Option<&Path>) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH")
        && !p.is_empty()
    {
        candidates.push(PathBuf::from(p));
    }
    for dir in
        crate::npu::deps::npu_runtime_search_dirs(dubu_core::core::NpuVendor::QualcommHexagon)
    {
        for name in ["ps-onnxruntime.dll", "onnxruntime.dll"] {
            let p = dir.join(name);
            if p.is_file() {
                candidates.push(p);
            }
        }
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
