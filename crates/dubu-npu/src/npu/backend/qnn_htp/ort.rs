#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QnnSessionKind {
    Single,
    Dual,
    Q4Nbits { block_size: usize },
    Q8W8a8,
}

/// Dynamic-input graph cache key (no weight hash needed: ONNX graphs take weights as runtime inputs).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QnnSessionKey {
    kind: QnnSessionKind,
    m: usize,
    k: usize,
    n: usize,
    perf_profile: u8,
}

#[allow(dead_code)]
fn current_qnn_power_profile_id() -> u8 {
    match crate::npu::backend::active_npu_power_profile() {
        dubu_core::core::NpuPowerProfile::Eco => 0,
        dubu_core::core::NpuPowerProfile::MaxEfficiency => 1,
        dubu_core::core::NpuPowerProfile::Balanced => 2,
        dubu_core::core::NpuPowerProfile::MaxPerf => 3,
    }
}

#[allow(dead_code)]
fn qnn_power_profile_tag(id: u8) -> &'static str {
    match id {
        0 => "eco",
        1 => "maxeff",
        3 => "maxperf",
        _ => "balanced",
    }
}

#[allow(dead_code)]
pub fn quant_graphs_enabled_from_val(val: Option<&str>) -> bool {
    val != Some("0")
}

#[allow(dead_code)]
pub fn quant_graphs_enabled() -> bool {
    crate::npu::backend::quant_graphs_enabled()
}

#[allow(dead_code)]
pub fn make_q4_zero_points(rows: usize, n_blocks: usize) -> Vec<u8> {
    // Two unsigned 4-bit zero-points (value 8 for Q4_0 offset-8 signed [-8..=7]) per byte.
    vec![0x88u8; rows * n_blocks.div_ceil(2)]
}

#[allow(dead_code)]
pub fn dequant_q4_packed_to_f16_kn(
    w_q4_packed: &[u8],
    w_scales_f16: &[u16],
    cols: usize,
    rows: usize,
    block_size: usize,
) -> crate::npu::error::Result<Vec<u16>> {
    use crate::npu::error::NpuError;

    let bs = block_size.max(16);
    let n_blocks = cols.div_ceil(bs);
    let block_bytes = (bs * 4).div_ceil(8);
    let need_w = rows
        .checked_mul(n_blocks)
        .and_then(|v| v.checked_mul(block_bytes))
        .ok_or_else(|| NpuError::ShapeMismatch("Q4 weight buffer size overflow".into()))?;
    let need_s = rows
        .checked_mul(n_blocks)
        .ok_or_else(|| NpuError::ShapeMismatch("Q4 scale buffer size overflow".into()))?;
    if w_q4_packed.len() < need_w || w_scales_f16.len() < need_s {
        return Err(NpuError::ShapeMismatch(format!(
            "Q4 buffer too small for [{rows}x{cols}] block_size={bs}: got w={} (need {need_w}), s={} (need {need_s})",
            w_q4_packed.len(),
            w_scales_f16.len()
        )));
    }

    let w_kn = crate::npu::backend::dequant_q4_packed_to_f16_kn_tiled(
        w_q4_packed,
        w_scales_f16,
        cols,
        rows,
        bs,
    );
    Ok(w_kn)
}

#[allow(dead_code)]
pub fn dequant_q8_to_f16_kn(
    w_q8: &[i8],
    w_scales_f16: &[u16],
    cols: usize,
    rows: usize,
    block_size: usize,
) -> crate::npu::error::Result<Vec<u16>> {
    use crate::npu::error::NpuError;

    let bs = block_size.max(16);
    let n_blocks = cols.div_ceil(bs);
    let need_w = rows
        .checked_mul(cols)
        .ok_or_else(|| NpuError::ShapeMismatch("Q8 weight buffer size overflow".into()))?;
    let need_s = rows
        .checked_mul(n_blocks)
        .ok_or_else(|| NpuError::ShapeMismatch("Q8 scale buffer size overflow".into()))?;
    if w_q8.len() < need_w || w_scales_f16.len() < need_s {
        return Err(NpuError::ShapeMismatch(format!(
            "Q8 buffer too small for [{rows}x{cols}] block_size={bs}: got w={} (need {need_w}), s={} (need {need_s})",
            w_q8.len(),
            w_scales_f16.len()
        )));
    }

    let w_kn = crate::npu::backend::dequant_q8_to_f16_kn_tiled(w_q8, w_scales_f16, cols, rows, bs);
    Ok(w_kn)
}

#[allow(dead_code)]
pub fn pack_w8_weights_per_channel_kn(
    w_q8: &[i8],
    w_scales_f16: &[u16],
    cols: usize,
    rows: usize,
    block_size: usize,
) -> crate::npu::error::Result<(Vec<i8>, Vec<u16>)> {
    use crate::npu::error::NpuError;
    use dubu_core::core::{f16_bits_to_f32, f32_to_f16_bits};

    let bs = block_size.max(16);
    let n_blocks = cols.div_ceil(bs);
    let need_w = rows
        .checked_mul(cols)
        .ok_or_else(|| NpuError::ShapeMismatch("Q8 weight buffer size overflow".into()))?;
    let need_s = rows
        .checked_mul(n_blocks)
        .ok_or_else(|| NpuError::ShapeMismatch("Q8 scale buffer size overflow".into()))?;
    if w_q8.len() < need_w || w_scales_f16.len() < need_s {
        return Err(NpuError::ShapeMismatch(format!(
            "Q8 buffer too small for [{rows}x{cols}] block_size={bs}"
        )));
    }

    let mut w_q_kn = vec![0i8; cols * rows];
    let mut w_scale_n = vec![0u16; rows];
    if n_blocks == 1 {
        for r in 0..rows {
            w_scale_n[r] = w_scales_f16[r];
            let src_row = &w_q8[r * cols..(r + 1) * cols];
            for c in 0..cols {
                w_q_kn[c * rows + r] = src_row[c];
            }
        }
    } else {
        // Requantize block-scaled rows into per-output-channel INT8 for `DequantizeLinear(axis=1)`.
        for r in 0..rows {
            let src_row = &w_q8[r * cols..(r + 1) * cols];
            let s_row = &w_scales_f16[r * n_blocks..(r + 1) * n_blocks];
            let mut max_abs = 0.0f32;
            for (c, &q) in src_row.iter().enumerate() {
                let d = f16_bits_to_f32(s_row[c / bs]);
                max_abs = max_abs.max((d * (q as f32)).abs());
            }
            if max_abs > 0.0 && max_abs.is_finite() {
                let s_bits = f32_to_f16_bits(max_abs / 127.0).clamp(1, 0x7BFF);
                let s = f16_bits_to_f32(s_bits);
                let inv = 1.0 / s;
                w_scale_n[r] = s_bits;
                for (c, &q) in src_row.iter().enumerate() {
                    let v = f16_bits_to_f32(s_row[c / bs]) * (q as f32);
                    w_q_kn[c * rows + r] = (v * inv).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
    }
    Ok((w_q_kn, w_scale_n))
}

#[allow(dead_code)]
pub fn quantize_activations_per_row_i8(
    x_f32: &[f32],
    m: usize,
    bucket_m: usize,
    k: usize,
) -> (Vec<i8>, Vec<u16>) {
    use dubu_core::core::{f16_bits_to_f32, f32_to_f16_bits};

    let mut x_q = vec![0i8; bucket_m * k];
    let mut x_scale = vec![0u16; bucket_m];
    for r in 0..m {
        let src = &x_f32[r * k..(r + 1) * k];
        let max_abs = src.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        if max_abs > 0.0 && max_abs.is_finite() {
            let s_bits = f32_to_f16_bits(max_abs / 127.0).clamp(1, 0x7BFF);
            let s = f16_bits_to_f32(s_bits);
            let inv = 1.0 / s;
            x_scale[r] = s_bits;
            let dst = &mut x_q[r * k..(r + 1) * k];
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = (v * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
    (x_q, x_scale)
}

/// Fallback VTCM size only used when neither a runtime request, a reported VTCM value
/// (`DUBU_QNN_VTCM_MB`), nor a known `htp_arch` generation supplies the hardware budget.
pub const QNN_VTCM_FALLBACK_MB: usize = 8;
/// Maximum canonical zero-spill Dual-HMX tile dimension (`1024 x 1024` FP16 = 2 MiB/tile).
pub const QNN_VTCM_TILE_MAX_DIM: usize = 1024;
/// Minimum canonical tile dimension when a very small VTCM budget is reported.
pub const QNN_VTCM_TILE_MIN_DIM: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QnnVtcmSource {
    /// Explicit `vtcm_mb` request (`> 0`) passed to the QNN HTP provider.
    Requested,
    /// Runtime-reported VTCM size supplied via `DUBU_QNN_VTCM_MB`.
    ReportedEnv,
    /// Known Hexagon HTP architecture default (V81/V79/V75/V73/V69/V68).
    ArchDefault,
    /// Safe 8 MiB fallback when the hardware is unknown.
    Fallback,
}

/// Dynamically resolved QNN HTP VTCM budget and zero-spill tile dimensions.
///
/// The host-side zero-spill weight threshold is derived from the resolved VTCM size with a 50%
/// safety margin for activations, double-buffer scratch, and compiler layout overhead instead of
/// hard-coding an 8 MiB VTCM / 4 MiB weight constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QnnVtcmBudget {
    pub arch: Option<&'static str>,
    pub requested_vtcm_mb: usize,
    pub reported_vtcm_mb: Option<usize>,
    pub resolved_vtcm_mb: usize,
    pub source: QnnVtcmSource,
    pub direct_weight_budget_bytes: usize,
    pub tile_k: usize,
    pub tile_n: usize,
}

/// Zero-spill weight payload budget for a given VTCM size (bytes).
///
/// Reserves half of VTCM for activations, double-buffer scratch, and compiler workspace, so
/// 4 MiB -> 2 MiB, 8 MiB -> 4 MiB, and 16 MiB -> 8 MiB weight budgets.
pub fn zero_spill_weight_budget_bytes_for_vtcm_mb(vtcm_mb: usize) -> usize {
    let vtcm_bytes = vtcm_mb.max(1).saturating_mul(1024 * 1024);
    (vtcm_bytes / 2).max(256 * 1024)
}

/// Pick the largest power-of-two tile dimension in `[128, 1024]` whose paired Dual-HMX tiles
/// (`2 * tile^2 * sizeof(u16)`) fit within the zero-spill weight budget.
pub fn qnn_tile_dim_for_weight_budget(weight_budget_bytes: usize) -> usize {
    let mut tile = QNN_VTCM_TILE_MAX_DIM;
    while tile > QNN_VTCM_TILE_MIN_DIM {
        let pair_bytes = 4usize.saturating_mul(tile).saturating_mul(tile);
        if pair_bytes <= weight_budget_bytes {
            break;
        }
        tile /= 2;
    }
    tile
}

/// Default VTCM MiB for a detected HTP architecture generation (V81/V79/V75 -> 8 MiB).
pub fn arch_default_vtcm_mb(arch: Option<&str>) -> Option<usize> {
    match arch {
        Some("81") | Some("79") | Some("75") => Some(8),
        Some("73") | Some("69") => Some(4),
        Some("68") => Some(2),
        _ => None,
    }
}

impl QnnVtcmBudget {
    pub fn resolve(
        arch: Option<&'static str>,
        requested_vtcm_mb: usize,
        reported_vtcm_mb: Option<usize>,
    ) -> Self {
        let reported_vtcm_mb = reported_vtcm_mb.filter(|&mb| mb > 0);
        let (resolved_vtcm_mb, source) = if requested_vtcm_mb > 0 {
            (requested_vtcm_mb, QnnVtcmSource::Requested)
        } else if let Some(mb) = reported_vtcm_mb {
            (mb, QnnVtcmSource::ReportedEnv)
        } else if let Some(mb) = arch_default_vtcm_mb(arch) {
            (mb, QnnVtcmSource::ArchDefault)
        } else {
            (QNN_VTCM_FALLBACK_MB, QnnVtcmSource::Fallback)
        };
        let direct_weight_budget_bytes =
            zero_spill_weight_budget_bytes_for_vtcm_mb(resolved_vtcm_mb);
        let tile = qnn_tile_dim_for_weight_budget(direct_weight_budget_bytes);
        Self {
            arch,
            requested_vtcm_mb,
            reported_vtcm_mb,
            resolved_vtcm_mb,
            source,
            direct_weight_budget_bytes,
            tile_k: tile,
            tile_n: tile,
        }
    }

    pub fn from_env(arch: Option<&'static str>, requested_vtcm_mb: usize) -> Self {
        let reported = std::env::var("DUBU_QNN_VTCM_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok());
        Self::resolve(arch, requested_vtcm_mb, reported)
    }

    pub fn source_label(self) -> &'static str {
        match self.source {
            QnnVtcmSource::Requested => "requested",
            QnnVtcmSource::ReportedEnv => "reported_env",
            QnnVtcmSource::ArchDefault => "arch_default",
            QnnVtcmSource::Fallback => "fallback",
        }
    }
}

#[cfg(target_os = "windows")]
pub mod windows_ort_qnn {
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
            let max_bytes = crate::npu::backend::max_npu_ram_bytes_hint()
                .min(SHARED_WEIGHT_CACHE_MAX_BYTES * 4);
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

    /// Live Qualcomm Hexagon HTP GEMM executor backed by ONNX Runtime QNN Execution Provider.
    ///
    /// Optimized for Snapdragon X2 Elite Extreme (`Hexagon V81`, `80 TOPS`):
    /// - Auto-detects `htp_arch` (`"81"`), `vtcm_mb=0` (max hardware VTCM), `enable_htp_spill_fill_buffer=1`,
    ///   and `enable_htp_shared_memory_allocator=1` (`QnnHtpShared` zero-copy FastRPC shared memory).
    /// - Tiles large matrices onto dynamically sized zero-spill VTCM-resident Dual-HMX graphs
    ///   (budget/tile dimensions derived from [`QnnVtcmBudget`], `spill_bytes=0`, up to
    ///   `7.1–9.6 TFLOPS` FP16 on V81) with bounded `QnnHtpShared` weight caching.
    ///
    /// Note: Field drop order is load-bearing and strictly acyclic — `io_scratch` and `weight_cache`
    /// drop BEFORE `shared_pool` (`OrtAllocator`), which drops BEFORE `sessions` (`OrtSession`),
    /// which drop BEFORE `ctx` (`OrtEnv`)!
    pub struct OrtQnnHtpExecutor {
        io_scratch: Mutex<HashMap<SessionKey, Arc<Mutex<SessionIoScratch>>>>,
        x_f16_scratch: Mutex<Vec<u16>>,
        weight_cache: Mutex<SharedWeightCache>,
        shared_pool: Mutex<Option<Arc<SharedMemPool>>>,
        sessions: Mutex<HashMap<SessionKey, Arc<OrtSessionHandle>>>,
        ctx: Arc<OrtContextGuard>,
        fns: Arc<OrtFns>,
        qnn_htp_dll_c: CString,
        htp_arch_c: Option<CString>,
        vtcm_budget: QnnVtcmBudget,
        htp_tier: AtomicU8,
        cache_dir: PathBuf,
        quant_q4_unsupported: AtomicBool,
        quant_q8_unsupported: AtomicBool,
    }

    impl Drop for OrtQnnHtpExecutor {
        fn drop(&mut self) {
            if let Ok(mut io) = self.io_scratch.lock() {
                io.clear();
            }
            if let Ok(mut wc) = self.weight_cache.lock() {
                wc.clear();
            }
            if let Ok(mut sp) = self.shared_pool.lock() {
                *sp = None;
            }
            if let Ok(mut ss) = self.sessions.lock() {
                ss.clear();
            }
        }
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
            let detected_arch = detect_htp_arch(qnn_htp_dll);
            let htp_arch_c = detected_arch.and_then(|a| CString::new(a).ok());
            let vtcm_budget = QnnVtcmBudget::from_env(detected_arch, 0);
            let resolved_cache = cache_dir.unwrap_or_else(ArtifactCache::default_cache_dir);
            tracing::info!(
                arch = ?vtcm_budget.arch,
                vtcm_mb = vtcm_budget.resolved_vtcm_mb,
                vtcm_source = vtcm_budget.source_label(),
                weight_budget_bytes = vtcm_budget.direct_weight_budget_bytes,
                tile_k = vtcm_budget.tile_k,
                tile_n = vtcm_budget.tile_n,
                "resolved QNN HTP VTCM budget"
            );

            Ok(Self {
                io_scratch: Mutex::new(HashMap::new()),
                x_f16_scratch: Mutex::new(Vec::new()),
                weight_cache: Mutex::new(SharedWeightCache::new()),
                shared_pool: Mutex::new(None),
                sessions: Mutex::new(HashMap::new()),
                ctx,
                fns,
                qnn_htp_dll_c,
                htp_arch_c,
                vtcm_budget,
                htp_tier: AtomicU8::new(0),
                cache_dir: resolved_cache,
                quant_q4_unsupported: AtomicBool::new(false),
                quant_q8_unsupported: AtomicBool::new(false),
            })
        }

        /// Return the detected HTP architecture string (e.g. `Some("81")` on Snapdragon X2).
        pub fn htp_arch(&self) -> Option<&str> {
            self.htp_arch_c.as_ref().and_then(|c| c.to_str().ok())
        }

        /// Resolved dynamic VTCM budget (size, zero-spill weight threshold, tile dimensions).
        pub fn vtcm_budget(&self) -> QnnVtcmBudget {
            self.vtcm_budget
        }

        /// Active QNN provider option tier (`"v81_full"`, `"legacy_vtcm8"`, `"legacy_noshm"`, or
        /// `"unset"` before the first session compilation).
        pub fn htp_session_tier(&self) -> &'static str {
            match self.htp_tier.load(Ordering::Acquire) {
                HTP_TIER_FULL_V81 => "v81_full",
                HTP_TIER_LEGACY_VTCM8 => "legacy_vtcm8",
                HTP_TIER_LEGACY_NOSHM => "legacy_noshm",
                _ => "unset",
            }
        }

        /// Return `true` once the `QnnHtpShared` FastRPC zero-copy allocator is active.
        pub fn has_shared_memory_allocator(&self) -> bool {
            self.shared_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_some()
        }

        fn select_m_bucket(m: usize) -> usize {
            QNN_MATMUL_BUCKETS
                .iter()
                .copied()
                .find(|&b| b >= m)
                .unwrap_or(QNN_MAX_M_BUCKET)
        }

        fn context_cache_path(&self, key: SessionKey) -> PathBuf {
            let ptag = super::qnn_power_profile_tag(key.perf_profile);
            let name = match key.kind {
                SessionKind::Single => {
                    format!("qnn_mm_{ptag}_m{}_k{}_n{}.onnx", key.m, key.k, key.n)
                }
                SessionKind::Dual => {
                    format!("qnn_dual_{ptag}_m{}_k{}_n{}.onnx", key.m, key.k, key.n)
                }
                SessionKind::Q4Nbits { block_size } => format!(
                    "qnn_q4nbits_{ptag}_bs{block_size}_m{}_k{}_n{}.onnx",
                    key.m, key.k, key.n
                ),
                SessionKind::Q8W8a8 => {
                    format!("qnn_q8w8a8_{ptag}_m{}_k{}_n{}.onnx", key.m, key.k, key.n)
                }
            };
            self.cache_dir.join(name)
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

            // Tier 1: Full Hexagon V81 / max-VTCM / shared-memory / spill-fill options.
            let mut keys: Vec<*const c_char> = vec![
                c"backend_path".as_ptr(),
                c"htp_performance_mode".as_ptr(),
                c"htp_graph_finalization_optimization_mode".as_ptr(),
                c"enable_htp_fp16_precision".as_ptr(),
                c"vtcm_mb".as_ptr(),
                c"rpc_control_latency".as_ptr(),
                c"enable_htp_shared_memory_allocator".as_ptr(),
                c"enable_htp_spill_fill_buffer".as_ptr(),
            ];
            let qnn_perf_mode = match crate::npu::backend::active_npu_power_profile() {
                dubu_core::core::NpuPowerProfile::Eco => c"power_saver".as_ptr(),
                dubu_core::core::NpuPowerProfile::MaxEfficiency => c"balanced".as_ptr(),
                dubu_core::core::NpuPowerProfile::Balanced => {
                    c"sustained_high_performance".as_ptr()
                }
                dubu_core::core::NpuPowerProfile::MaxPerf => c"burst".as_ptr(),
            };
            let mut vals: Vec<*const c_char> = vec![
                self.qnn_htp_dll_c.as_ptr(),
                qnn_perf_mode,
                c"2".as_ptr(),
                c"1".as_ptr(),
                c"0".as_ptr(),
                c"10".as_ptr(),
                c"1".as_ptr(),
                c"1".as_ptr(),
            ];
            if let Some(ref arch_c) = self.htp_arch_c {
                keys.push(c"htp_arch".as_ptr());
                vals.push(arch_c.as_ptr());
            }

            let mut st_ep = unsafe {
                (self.fns.append_ep)(
                    so,
                    c"QNN".as_ptr(),
                    keys.as_ptr(),
                    vals.as_ptr(),
                    keys.len(),
                )
            };
            let mut tier = HTP_TIER_FULL_V81;
            if self
                .fns
                .check(st_ep, "SessionOptionsAppendExecutionProvider(QNN-V81)")
                .is_err()
            {
                // Tier 2: Older QNN/ORT build without `htp_arch` / `spill_fill_buffer` / `vtcm_mb=0`.
                // This is an explicit, recorded configuration fallback (not silent): `vtcm_mb`
                // becomes `8` instead of `0` (max hardware VTCM) and `htp_arch` is omitted.
                tracing::warn!(
                    "QNN HTP full V81 provider options rejected; falling back to legacy vtcm_mb=8 tier"
                );
                let keys_fb = [
                    c"backend_path".as_ptr(),
                    c"htp_performance_mode".as_ptr(),
                    c"htp_graph_finalization_optimization_mode".as_ptr(),
                    c"enable_htp_fp16_precision".as_ptr(),
                    c"vtcm_mb".as_ptr(),
                    c"rpc_control_latency".as_ptr(),
                    c"enable_htp_shared_memory_allocator".as_ptr(),
                ];
                let vals_fb = [
                    self.qnn_htp_dll_c.as_ptr(),
                    qnn_perf_mode,
                    c"2".as_ptr(),
                    c"1".as_ptr(),
                    c"8".as_ptr(),
                    c"10".as_ptr(),
                    c"1".as_ptr(),
                ];
                st_ep = unsafe {
                    (self.fns.append_ep)(
                        so,
                        c"QNN".as_ptr(),
                        keys_fb.as_ptr(),
                        vals_fb.as_ptr(),
                        keys_fb.len(),
                    )
                };
                tier = HTP_TIER_LEGACY_VTCM8;
                if self
                    .fns
                    .check(st_ep, "SessionOptionsAppendExecutionProvider(QNN+SHM)")
                    .is_err()
                {
                    tracing::warn!(
                        "QNN HTP shared-memory allocator option rejected; falling back without QnnHtpShared"
                    );
                    st_ep = unsafe {
                        (self.fns.append_ep)(
                            so,
                            c"QNN".as_ptr(),
                            keys_fb.as_ptr(),
                            vals_fb.as_ptr(),
                            keys_fb.len() - 1,
                        )
                    };
                    tier = HTP_TIER_LEGACY_NOSHM;
                }
            }
            if let Err(e) = self
                .fns
                .check(st_ep, "SessionOptionsAppendExecutionProvider(QNN)")
            {
                unsafe { (self.fns.release_session_options)(so) };
                return Err(e);
            }
            self.htp_tier.store(tier, Ordering::Release);
            Ok(so)
        }

        fn ensure_shared_pool(&self, anchor: &Arc<OrtSessionHandle>) -> Option<Arc<SharedMemPool>> {
            let mut guard = self.shared_pool.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ref pool) = *guard {
                return Some(Arc::clone(pool));
            }
            let mut mem_info: *mut c_void = core::ptr::null_mut();
            let st_m = unsafe {
                (self.fns.create_memory_info)(
                    c"QnnHtpShared".as_ptr(),
                    ORT_DEVICE_ALLOCATOR,
                    0,
                    ORT_MEM_TYPE_DEFAULT,
                    &raw mut mem_info,
                )
            };
            if self
                .fns
                .check(st_m, "CreateMemoryInfo(QnnHtpShared)")
                .is_err()
                || mem_info.is_null()
            {
                return None;
            }
            let mut alloc: *mut c_void = core::ptr::null_mut();
            let st_a =
                unsafe { (self.fns.create_allocator)(anchor.session, mem_info, &raw mut alloc) };
            if self
                .fns
                .check(st_a, "CreateAllocator(QnnHtpShared)")
                .is_err()
                || alloc.is_null()
            {
                unsafe { (self.fns.release_memory_info)(mem_info) };
                return None;
            }
            let pool = Arc::new(SharedMemPool {
                allocator: alloc,
                mem_info,
                _anchor_session: Arc::clone(anchor),
                fns: Arc::clone(&self.fns),
                alloc_guard: Mutex::new(()),
            });
            *guard = Some(Arc::clone(&pool));
            Some(pool)
        }

        fn get_or_compile_session(&self, key: SessionKey) -> Result<Arc<OrtSessionHandle>> {
            {
                let guard = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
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
                        session: sess,
                        fns: Arc::clone(&self.fns),
                    });
                    let mut guard = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
                    let entry = guard.entry(key).or_insert_with(|| Arc::clone(&handle));
                    let out = Arc::clone(entry);
                    drop(guard);
                    let _ = self.ensure_shared_pool(&out);
                    return Ok(out);
                }
                let _ = std::fs::remove_file(&ctx_path);
            }

            let _ = std::fs::create_dir_all(&self.cache_dir);
            let model_bytes = match key.kind {
                SessionKind::Single => build_fp16_matmul_model(key.m, key.k, key.n),
                SessionKind::Dual => build_fp16_dual_matmul_model(key.m, key.k, key.n),
                SessionKind::Q4Nbits { block_size } => {
                    build_matmul_nbits_model(key.m, key.k, key.n, 4, block_size)
                }
                SessionKind::Q8W8a8 => build_w8a8_matmul_model(key.m, key.k, key.n),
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
                session: sess,
                fns: Arc::clone(&self.fns),
            });
            let mut guard = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
            let entry = guard.entry(key).or_insert_with(|| Arc::clone(&handle));
            let out = Arc::clone(entry);
            drop(guard);
            let _ = self.ensure_shared_pool(&out);
            Ok(out)
        }

        fn make_cpu_typed_tensor(
            &self,
            ptr: *mut c_void,
            byte_len: usize,
            dims: &[i64],
            elem_type: c_int,
        ) -> Result<OrtValueGuard<'_>> {
            let mut val: *mut c_void = core::ptr::null_mut();
            let st = unsafe {
                (self.fns.create_tensor_with_data)(
                    self.ctx.mem_info,
                    ptr,
                    byte_len,
                    dims.as_ptr(),
                    dims.len(),
                    elem_type,
                    &raw mut val,
                )
            };
            self.fns.check(st, "CreateTensorWithDataAsOrtValue")?;
            Ok(OrtValueGuard {
                val,
                fns: &self.fns,
            })
        }

        fn make_cpu_f16_tensor(&self, data: &[u16], dims: &[i64; 2]) -> Result<*mut c_void> {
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

        fn get_or_pack_shared_weight_tiles(
            &self,
            pool: &Arc<SharedMemPool>,
            w_kn_f16: &[u16],
            k: usize,
            n: usize,
            tile_k: usize,
            tile_n: usize,
        ) -> Result<Arc<CachedWeightTiles>> {
            let key = WeightTileCacheKey {
                k,
                n,
                tile_k,
                tile_n,
                fingerprint: weight_content_fingerprint(&w_kn_f16[..k * n]),
            };
            {
                let guard = self.weight_cache.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(hit) = guard.get(&key) {
                    return Ok(hit);
                }
            }

            let k_tiles = k.div_ceil(tile_k);
            let n_tiles = n.div_ceil(tile_n);
            let mut tiles = Vec::with_capacity(k_tiles * n_tiles);
            for kb in 0..k_tiles {
                let k0 = kb * tile_k;
                let ck = (k - k0).min(tile_k);
                for nb in 0..n_tiles {
                    let n0 = nb * tile_n;
                    let cn = (n - n0).min(tile_n);
                    let mut st = SharedTensor::alloc_f16(pool, tile_k, tile_n)?;
                    let dst = st.as_mut_slice();
                    if ck == tile_k && cn == tile_n && n == tile_n && k == tile_k {
                        dst.copy_from_slice(&w_kn_f16[..tile_k * tile_n]);
                    } else {
                        if ck < tile_k || cn < tile_n {
                            dst.fill(0);
                        }
                        for kr in 0..ck {
                            let src_row = &w_kn_f16[(k0 + kr) * n + n0..(k0 + kr) * n + n0 + cn];
                            dst[kr * tile_n..kr * tile_n + cn].copy_from_slice(src_row);
                        }
                    }
                    tiles.push(Arc::new(st));
                }
            }
            let bytes = k_tiles * n_tiles * tile_k * tile_n * core::mem::size_of::<u16>();
            let cached = Arc::new(CachedWeightTiles { tiles, bytes });
            let mut guard = self.weight_cache.lock().unwrap_or_else(|e| e.into_inner());
            guard.insert(key, Arc::clone(&cached));
            Ok(cached)
        }

        fn get_or_alloc_io_scratch(
            &self,
            pool: &Arc<SharedMemPool>,
            key: SessionKey,
        ) -> Result<Arc<Mutex<SessionIoScratch>>> {
            {
                let guard = self.io_scratch.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(s) = guard.get(&key) {
                    return Ok(Arc::clone(s));
                }
            }
            let x = SharedTensor::alloc_f16(pool, key.m, key.k)?;
            let y0 = SharedTensor::alloc_f16(pool, key.m, key.n)?;
            let y1 = if key.kind == SessionKind::Dual {
                Some(SharedTensor::alloc_f16(pool, key.m, key.n)?)
            } else {
                None
            };
            let entry = Arc::new(Mutex::new(SessionIoScratch { x, y0, y1 }));
            let mut guard = self.io_scratch.lock().unwrap_or_else(|e| e.into_inner());
            let slot = guard.entry(key).or_insert_with(|| Arc::clone(&entry));
            Ok(Arc::clone(slot))
        }

        fn run_single_cpu_fallback(
            &self,
            sess: &OrtSessionHandle,
            x_f16: &[u16],
            w_kn_f16: &[u16],
            bucket_m: usize,
            m: usize,
            k: usize,
            n: usize,
        ) -> Result<Vec<u16>> {
            let mut x_padded;
            let x_slice: &[u16] = if m == bucket_m {
                &x_f16[..m * k]
            } else {
                x_padded = vec![0u16; bucket_m * k];
                x_padded[..m * k].copy_from_slice(&x_f16[..m * k]);
                &x_padded
            };
            let mut y_buf = vec![0u16; bucket_m * n];

            let x_val = self.make_cpu_f16_tensor(x_slice, &[bucket_m as i64, k as i64])?;
            let w_val = match self.make_cpu_f16_tensor(&w_kn_f16[..k * n], &[k as i64, n as i64]) {
                Ok(v) => v,
                Err(e) => {
                    unsafe { (self.fns.release_value)(x_val) };
                    return Err(e);
                }
            };
            let y_val = match self.make_cpu_f16_tensor(&y_buf, &[bucket_m as i64, n as i64]) {
                Ok(v) => v,
                Err(e) => {
                    unsafe {
                        (self.fns.release_value)(x_val);
                        (self.fns.release_value)(w_val);
                    }
                    return Err(e);
                }
            };

            let in_names = [c"X".as_ptr(), c"W".as_ptr()];
            let in_vals = [x_val.cast_const(), w_val.cast_const()];
            let out_names = [c"Y".as_ptr()];
            let mut out_vals = [y_val];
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
                (self.fns.release_value)(y_val);
            }
            self.fns.check(st, "OrtRun(QNN MatMul)")?;
            y_buf.truncate(m * n);
            Ok(y_buf)
        }

        fn run_dual_cpu_fallback(
            &self,
            sess: &OrtSessionHandle,
            x_f16: &[u16],
            w0_kn_f16: &[u16],
            w1_kn_f16: &[u16],
            bucket_m: usize,
            m: usize,
            k: usize,
            n: usize,
        ) -> Result<(Vec<u16>, Vec<u16>)> {
            let mut x_padded;
            let x_slice: &[u16] = if m == bucket_m {
                &x_f16[..m * k]
            } else {
                x_padded = vec![0u16; bucket_m * k];
                x_padded[..m * k].copy_from_slice(&x_f16[..m * k]);
                &x_padded
            };
            let mut y0_buf = vec![0u16; bucket_m * n];
            let mut y1_buf = vec![0u16; bucket_m * n];

            let x_val = self.make_cpu_f16_tensor(x_slice, &[bucket_m as i64, k as i64])?;
            let w0_val = match self.make_cpu_f16_tensor(&w0_kn_f16[..k * n], &[k as i64, n as i64])
            {
                Ok(v) => v,
                Err(e) => {
                    unsafe { (self.fns.release_value)(x_val) };
                    return Err(e);
                }
            };
            let w1_val = match self.make_cpu_f16_tensor(&w1_kn_f16[..k * n], &[k as i64, n as i64])
            {
                Ok(v) => v,
                Err(e) => {
                    unsafe {
                        (self.fns.release_value)(x_val);
                        (self.fns.release_value)(w0_val);
                    }
                    return Err(e);
                }
            };
            let y0_val = match self.make_cpu_f16_tensor(&y0_buf, &[bucket_m as i64, n as i64]) {
                Ok(v) => v,
                Err(e) => {
                    unsafe {
                        (self.fns.release_value)(x_val);
                        (self.fns.release_value)(w0_val);
                        (self.fns.release_value)(w1_val);
                    }
                    return Err(e);
                }
            };
            let y1_val = match self.make_cpu_f16_tensor(&y1_buf, &[bucket_m as i64, n as i64]) {
                Ok(v) => v,
                Err(e) => {
                    unsafe {
                        (self.fns.release_value)(x_val);
                        (self.fns.release_value)(w0_val);
                        (self.fns.release_value)(w1_val);
                        (self.fns.release_value)(y0_val);
                    }
                    return Err(e);
                }
            };

            let in_names = [c"X".as_ptr(), c"W0".as_ptr(), c"W1".as_ptr()];
            let in_vals = [x_val.cast_const(), w0_val.cast_const(), w1_val.cast_const()];
            let out_names = [c"Y0".as_ptr(), c"Y1".as_ptr()];
            let mut out_vals = [y0_val, y1_val];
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
                (self.fns.release_value)(y0_val);
                (self.fns.release_value)(y1_val);
            }
            self.fns.check(st, "OrtRun(QNN DualMatMul)")?;
            y0_buf.truncate(m * n);
            y1_buf.truncate(m * n);
            Ok((y0_buf, y1_buf))
        }

        fn run_single_direct_f16(
            &self,
            x_f16: &[u16],
            w_kn_f16: &[u16],
            m: usize,
            k: usize,
            n: usize,
        ) -> Result<Vec<u16>> {
            let bucket_m = Self::select_m_bucket(m);
            let key = SessionKey {
                kind: SessionKind::Single,
                m: bucket_m,
                k,
                n,
                perf_profile: super::current_qnn_power_profile_id(),
            };
            let sess = self.get_or_compile_session(key)?;
            if let Some(pool) = self.ensure_shared_pool(&sess) {
                let w_tiles = self.get_or_pack_shared_weight_tiles(&pool, w_kn_f16, k, n, k, n)?;
                let scratch_arc = self.get_or_alloc_io_scratch(&pool, key)?;
                let mut scratch = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
                let x_dst = scratch.x.as_mut_slice();
                x_dst[..m * k].copy_from_slice(&x_f16[..m * k]);
                if m < bucket_m {
                    x_dst[m * k..].fill(0);
                }
                let in_names = [c"X".as_ptr(), c"W".as_ptr()];
                let in_vals = [
                    scratch.x.val.cast_const(),
                    w_tiles.tiles[0].val.cast_const(),
                ];
                let out_names = [c"Y".as_ptr()];
                let mut out_vals = [scratch.y0.val];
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
                self.fns.check(st, "OrtRun(QNN MatMul SHM)")?;
                return Ok(scratch.y0.as_slice()[..m * n].to_vec());
            }
            self.run_single_cpu_fallback(&sess, x_f16, w_kn_f16, bucket_m, m, k, n)
        }

        fn execute_f32_out(
            &self,
            x_f16: &[u16],
            w_kn_f16: &[u16],
            m: usize,
            k: usize,
            n: usize,
        ) -> Result<Vec<f32>> {
            if x_f16.len() < m * k || w_kn_f16.len() < k * n {
                return Err(NpuError::ShapeMismatch(format!(
                    "QNN f16 input len mismatch for [{m}x{k}x{n}]"
                )));
            }
            if m == 0 || k == 0 || n == 0 {
                return Ok(Vec::new());
            }

            // Small VTCM-resident matrices: direct zero-spill single MatMul using the dynamically
            // resolved weight budget (derived from reported/arch VTCM, not a fixed 8 MiB constant).
            let w_bytes = k.saturating_mul(n).saturating_mul(2);
            let direct_dim_cap = self.vtcm_budget.tile_k.saturating_mul(2);
            if w_bytes <= self.vtcm_budget.direct_weight_budget_bytes
                && k <= direct_dim_cap
                && n <= direct_dim_cap
            {
                let mut out_f32 = vec![0.0f32; m * n];
                let mut row = 0;
                while row < m {
                    let cm = (m - row).min(QNN_MAX_M_BUCKET);
                    let y_h = self.run_single_direct_f16(
                        &x_f16[row * k..(row + cm) * k],
                        w_kn_f16,
                        cm,
                        k,
                        n,
                    )?;
                    f16_bits_to_f32_slice(&y_h, &mut out_f32[row * n..(row + cm) * n]);
                    row += cm;
                }
                return Ok(out_f32);
            }

            // Large LLM matrices: zero-spill VTCM Dual-HMX tiling using dynamic VTCM tile dims.
            // DETERMINISM AUDIT: each `OrtRun` below is synchronous (FastRPC fence completed before
            // it returns), and the paired tiles / trailing odd N-tile accumulate into `acc_f32`
            // in fixed ascending `(m0, kb, nb)` order before `scratch.y0`/`y1` are reused.
            let tile_k = self.vtcm_budget.tile_k.min(QNN_VTCM_TILE_CAP);
            let tile_n = self.vtcm_budget.tile_n.min(QNN_VTCM_TILE_CAP);
            let k_tiles = k.div_ceil(tile_k);
            let n_tiles = n.div_ceil(tile_n);

            // Compile/fetch canonical tiled sessions up front so `shared_pool` is guaranteed initialized.
            let first_bucket = Self::select_m_bucket(m.min(QNN_MAX_M_BUCKET));
            let need_dual = n_tiles >= 2;
            let need_single = (n_tiles & 1) == 1;
            let anchor_key = SessionKey {
                kind: if need_dual {
                    SessionKind::Dual
                } else {
                    SessionKind::Single
                },
                m: first_bucket,
                k: tile_k,
                n: tile_n,
                perf_profile: super::current_qnn_power_profile_id(),
            };
            let anchor_sess = self.get_or_compile_session(anchor_key)?;
            let pool_opt = self.ensure_shared_pool(&anchor_sess);

            let mut acc_f32 = vec![0.0f32; m * n];
            let mut tmp_row = vec![0.0f32; tile_n];

            if let Some(pool) = pool_opt {
                let t_pack = std::time::Instant::now();
                let w_cached =
                    self.get_or_pack_shared_weight_tiles(&pool, w_kn_f16, k, n, tile_k, tile_n)?;
                let pack_us = t_pack.elapsed().as_micros() as u64;
                if crate::npu::backend::npu_profile_enabled() {
                    eprintln!(
                        "[dubu-npu-profile] qnn_htp shape=[{m}x{k}x{n}] tiles={k_tiles}x{n_tiles} w_pack={pack_us}us"
                    );
                }
                let mut m0 = 0;
                while m0 < m {
                    let cm = (m - m0).min(QNN_MAX_M_BUCKET);
                    let bucket_m = Self::select_m_bucket(cm);
                    let dual_sess = if need_dual {
                        let dk = SessionKey {
                            kind: SessionKind::Dual,
                            m: bucket_m,
                            k: tile_k,
                            n: tile_n,
                            perf_profile: super::current_qnn_power_profile_id(),
                        };
                        Some((dk, self.get_or_compile_session(dk)?))
                    } else {
                        None
                    };
                    let single_sess = if need_single {
                        let sk = SessionKey {
                            kind: SessionKind::Single,
                            m: bucket_m,
                            k: tile_k,
                            n: tile_n,
                            perf_profile: super::current_qnn_power_profile_id(),
                        };
                        Some((sk, self.get_or_compile_session(sk)?))
                    } else {
                        None
                    };

                    for kb in 0..k_tiles {
                        let k0 = kb * tile_k;
                        let ck = (k - k0).min(tile_k);

                        // Dual-HMX paired N-tiles: 1024 x (1024 + 1024) = 4 MiB VTCM, spill=0!
                        if let Some((dk, ref dsess)) = dual_sess {
                            let scratch_arc = self.get_or_alloc_io_scratch(&pool, dk)?;
                            let mut scratch = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
                            // Pack X[m0..m0+cm, k0..k0+ck] once into shared X buffer.
                            let x_dst = scratch.x.as_mut_slice();
                            if ck == tile_k && cm == bucket_m && k == tile_k {
                                x_dst.copy_from_slice(&x_f16[m0 * k..(m0 + cm) * k]);
                            } else {
                                if cm < bucket_m || ck < tile_k {
                                    x_dst.fill(0);
                                }
                                for r in 0..cm {
                                    let src = &x_f16[(m0 + r) * k + k0..(m0 + r) * k + k0 + ck];
                                    x_dst[r * tile_k..r * tile_k + ck].copy_from_slice(src);
                                }
                            }
                            let y1_t = scratch.y1.as_ref().ok_or_else(|| {
                                NpuError::ExecutionFailed("missing dual Y1 scratch".into())
                            })?;
                            let in_names = [c"X".as_ptr(), c"W0".as_ptr(), c"W1".as_ptr()];
                            let out_names = [c"Y0".as_ptr(), c"Y1".as_ptr()];

                            let mut nb = 0;
                            while nb + 1 < n_tiles {
                                let w0 = &w_cached.tiles[kb * n_tiles + nb];
                                let w1 = &w_cached.tiles[kb * n_tiles + nb + 1];
                                let in_vals = [
                                    scratch.x.val.cast_const(),
                                    w0.val.cast_const(),
                                    w1.val.cast_const(),
                                ];
                                let mut out_vals = [scratch.y0.val, y1_t.val];
                                let st = unsafe {
                                    (self.fns.run)(
                                        dsess.session,
                                        core::ptr::null(),
                                        in_names.as_ptr(),
                                        in_vals.as_ptr(),
                                        3,
                                        out_names.as_ptr(),
                                        2,
                                        out_vals.as_mut_ptr(),
                                    )
                                };
                                self.fns.check(st, "OrtRun(QNN VTCM Dual-HMX)")?;

                                let n0_a = nb * tile_n;
                                let cn_a = (n - n0_a).min(tile_n);
                                accum_f16_tile_into_f32(
                                    scratch.y0.as_slice(),
                                    tile_n,
                                    &mut acc_f32,
                                    n,
                                    m0,
                                    n0_a,
                                    cm,
                                    cn_a,
                                    &mut tmp_row,
                                );
                                let n0_b = (nb + 1) * tile_n;
                                let cn_b = (n - n0_b).min(tile_n);
                                accum_f16_tile_into_f32(
                                    y1_t.as_slice(),
                                    tile_n,
                                    &mut acc_f32,
                                    n,
                                    m0,
                                    n0_b,
                                    cm,
                                    cn_b,
                                    &mut tmp_row,
                                );
                                nb += 2;
                            }
                        }

                        // Trailing odd N-tile via single VTCM-resident MatMul [bucket_m, 1024, 1024].
                        if let Some((sk, ref ssess)) = single_sess {
                            let nb = n_tiles - 1;
                            let scratch_arc = self.get_or_alloc_io_scratch(&pool, sk)?;
                            let mut scratch = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
                            let x_dst = scratch.x.as_mut_slice();
                            if ck == tile_k && cm == bucket_m && k == tile_k {
                                x_dst.copy_from_slice(&x_f16[m0 * k..(m0 + cm) * k]);
                            } else {
                                if cm < bucket_m || ck < tile_k {
                                    x_dst.fill(0);
                                }
                                for r in 0..cm {
                                    let src = &x_f16[(m0 + r) * k + k0..(m0 + r) * k + k0 + ck];
                                    x_dst[r * tile_k..r * tile_k + ck].copy_from_slice(src);
                                }
                            }
                            let w_tile = &w_cached.tiles[kb * n_tiles + nb];
                            let in_names = [c"X".as_ptr(), c"W".as_ptr()];
                            let in_vals = [scratch.x.val.cast_const(), w_tile.val.cast_const()];
                            let out_names = [c"Y".as_ptr()];
                            let mut out_vals = [scratch.y0.val];
                            let st = unsafe {
                                (self.fns.run)(
                                    ssess.session,
                                    core::ptr::null(),
                                    in_names.as_ptr(),
                                    in_vals.as_ptr(),
                                    2,
                                    out_names.as_ptr(),
                                    1,
                                    out_vals.as_mut_ptr(),
                                )
                            };
                            self.fns.check(st, "OrtRun(QNN VTCM Tail)")?;

                            let n0 = nb * tile_n;
                            let cn = (n - n0).min(tile_n);
                            accum_f16_tile_into_f32(
                                scratch.y0.as_slice(),
                                tile_n,
                                &mut acc_f32,
                                n,
                                m0,
                                n0,
                                cm,
                                cn,
                                &mut tmp_row,
                            );
                        }
                    }
                    m0 += cm;
                }
                return Ok(acc_f32);
            }

            // CPU-memory fallback path if driver lacks `QnnHtpShared` allocator.
            let mut x_tile_buf = vec![0u16; QNN_MAX_M_BUCKET * tile_k];
            let mut w_tile_buf = vec![0u16; tile_k * tile_n];
            let mut m0 = 0;
            while m0 < m {
                let cm = (m - m0).min(QNN_MAX_M_BUCKET);
                let bucket_m = Self::select_m_bucket(cm);
                let sk = SessionKey {
                    kind: SessionKind::Single,
                    m: bucket_m,
                    k: tile_k,
                    n: tile_n,
                    perf_profile: super::current_qnn_power_profile_id(),
                };
                let ssess = self.get_or_compile_session(sk)?;
                for kb in 0..k_tiles {
                    let k0 = kb * tile_k;
                    let ck = (k - k0).min(tile_k);
                    x_tile_buf[..cm * tile_k].fill(0);
                    for r in 0..cm {
                        let src = &x_f16[(m0 + r) * k + k0..(m0 + r) * k + k0 + ck];
                        x_tile_buf[r * tile_k..r * tile_k + ck].copy_from_slice(src);
                    }
                    for nb in 0..n_tiles {
                        let n0 = nb * tile_n;
                        let cn = (n - n0).min(tile_n);
                        w_tile_buf.fill(0);
                        for kr in 0..ck {
                            let src = &w_kn_f16[(k0 + kr) * n + n0..(k0 + kr) * n + n0 + cn];
                            w_tile_buf[kr * tile_n..kr * tile_n + cn].copy_from_slice(src);
                        }
                        let y_tile = self.run_single_cpu_fallback(
                            &ssess,
                            &x_tile_buf[..cm * tile_k],
                            &w_tile_buf,
                            bucket_m,
                            cm,
                            tile_k,
                            tile_n,
                        )?;
                        accum_f16_tile_into_f32(
                            &y_tile,
                            tile_n,
                            &mut acc_f32,
                            n,
                            m0,
                            n0,
                            cm,
                            cn,
                            &mut tmp_row,
                        );
                    }
                }
                m0 += cm;
            }
            Ok(acc_f32)
        }

        /// Execute `out_f16[m, n] = x_f16[m, k] * w_kn_f16[k, n]`.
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
            let w_bytes = k.saturating_mul(n).saturating_mul(2);
            let direct_dim_cap = self.vtcm_budget.tile_k.saturating_mul(2);
            if w_bytes <= self.vtcm_budget.direct_weight_budget_bytes
                && k <= direct_dim_cap
                && n <= direct_dim_cap
                && m <= QNN_MAX_M_BUCKET
            {
                return self.run_single_direct_f16(x_f16, w_kn_f16, m, k, n);
            }
            let out_f32 = self.execute_f32_out(x_f16, w_kn_f16, m, k, n)?;
            let mut out_f16 = vec![0u16; out_f32.len()];
            f32_to_f16_bits_slice(&out_f32, &mut out_f16);
            Ok(out_f16)
        }

        fn execute_dual_f32_out(
            &self,
            x_f16: &[u16],
            w0_kn_f16: &[u16],
            w1_kn_f16: &[u16],
            m: usize,
            k: usize,
            n: usize,
        ) -> Result<(Vec<f32>, Vec<f32>)> {
            if x_f16.len() < m * k || w0_kn_f16.len() < k * n || w1_kn_f16.len() < k * n {
                return Err(NpuError::ShapeMismatch(
                    "dual QNN GEMM buffer too small".into(),
                ));
            }
            if m == 0 || k == 0 || n == 0 {
                return Ok((Vec::new(), Vec::new()));
            }

            // Small VTCM-resident dual direct path (both weights <= the dynamic zero-spill budget).
            let dual_w_bytes = k.saturating_mul(n).saturating_mul(4);
            let dual_dim_cap = self.vtcm_budget.tile_k;
            if dual_w_bytes <= self.vtcm_budget.direct_weight_budget_bytes
                && k <= dual_dim_cap
                && n <= dual_dim_cap
            {
                let mut y0_f32 = vec![0.0f32; m * n];
                let mut y1_f32 = vec![0.0f32; m * n];
                let mut row = 0;
                while row < m {
                    let cm = (m - row).min(QNN_MAX_M_BUCKET);
                    let bucket_m = Self::select_m_bucket(cm);
                    let key = SessionKey {
                        kind: SessionKind::Dual,
                        m: bucket_m,
                        k,
                        n,
                        perf_profile: super::current_qnn_power_profile_id(),
                    };
                    let sess = self.get_or_compile_session(key)?;
                    if let Some(pool) = self.ensure_shared_pool(&sess) {
                        let w0_c =
                            self.get_or_pack_shared_weight_tiles(&pool, w0_kn_f16, k, n, k, n)?;
                        let w1_c =
                            self.get_or_pack_shared_weight_tiles(&pool, w1_kn_f16, k, n, k, n)?;
                        let scratch_arc = self.get_or_alloc_io_scratch(&pool, key)?;
                        let mut scratch = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
                        let x_dst = scratch.x.as_mut_slice();
                        x_dst[..cm * k].copy_from_slice(&x_f16[row * k..(row + cm) * k]);
                        if cm < bucket_m {
                            x_dst[cm * k..].fill(0);
                        }
                        let y1_t = scratch.y1.as_ref().ok_or_else(|| {
                            NpuError::ExecutionFailed("missing dual Y1 scratch".into())
                        })?;
                        let in_names = [c"X".as_ptr(), c"W0".as_ptr(), c"W1".as_ptr()];
                        let in_vals = [
                            scratch.x.val.cast_const(),
                            w0_c.tiles[0].val.cast_const(),
                            w1_c.tiles[0].val.cast_const(),
                        ];
                        let out_names = [c"Y0".as_ptr(), c"Y1".as_ptr()];
                        let mut out_vals = [scratch.y0.val, y1_t.val];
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
                        self.fns.check(st, "OrtRun(QNN DualMatMul SHM)")?;
                        f16_bits_to_f32_slice(
                            &scratch.y0.as_slice()[..cm * n],
                            &mut y0_f32[row * n..(row + cm) * n],
                        );
                        f16_bits_to_f32_slice(
                            &y1_t.as_slice()[..cm * n],
                            &mut y1_f32[row * n..(row + cm) * n],
                        );
                    } else {
                        let (y0_h, y1_h) = self.run_dual_cpu_fallback(
                            &sess,
                            &x_f16[row * k..(row + cm) * k],
                            w0_kn_f16,
                            w1_kn_f16,
                            bucket_m,
                            cm,
                            k,
                            n,
                        )?;
                        f16_bits_to_f32_slice(&y0_h, &mut y0_f32[row * n..(row + cm) * n]);
                        f16_bits_to_f32_slice(&y1_h, &mut y1_f32[row * n..(row + cm) * n]);
                    }
                    row += cm;
                }
                return Ok((y0_f32, y1_f32));
            }

            // Large DualMatMul: zero-spill VTCM Dual-HMX tiling sharing X_k across W0 & W1.
            // DETERMINISM AUDIT: synchronous `OrtRun` completes before the host accumulation of
            // `scratch.y0`/`y1`; reuse occurs only after both tiles are accumulated in fixed order.
            let tile_k = self.vtcm_budget.tile_k.min(QNN_VTCM_TILE_CAP);
            let tile_n = self.vtcm_budget.tile_n.min(QNN_VTCM_TILE_CAP);
            let k_tiles = k.div_ceil(tile_k);
            let n_tiles = n.div_ceil(tile_n);
            let first_bucket = Self::select_m_bucket(m.min(QNN_MAX_M_BUCKET));
            let anchor_key = SessionKey {
                kind: SessionKind::Dual,
                m: first_bucket,
                k: tile_k,
                n: tile_n,
                perf_profile: super::current_qnn_power_profile_id(),
            };
            let anchor_sess = self.get_or_compile_session(anchor_key)?;
            let Some(pool) = self.ensure_shared_pool(&anchor_sess) else {
                let y0 = self.execute_f32_out(x_f16, w0_kn_f16, m, k, n)?;
                let y1 = self.execute_f32_out(x_f16, w1_kn_f16, m, k, n)?;
                return Ok((y0, y1));
            };

            let w0_cached =
                self.get_or_pack_shared_weight_tiles(&pool, w0_kn_f16, k, n, tile_k, tile_n)?;
            let w1_cached =
                self.get_or_pack_shared_weight_tiles(&pool, w1_kn_f16, k, n, tile_k, tile_n)?;

            let mut acc0 = vec![0.0f32; m * n];
            let mut acc1 = vec![0.0f32; m * n];
            let mut tmp_row = vec![0.0f32; tile_n];

            let mut m0 = 0;
            while m0 < m {
                let cm = (m - m0).min(QNN_MAX_M_BUCKET);
                let bucket_m = Self::select_m_bucket(cm);
                let dk = SessionKey {
                    kind: SessionKind::Dual,
                    m: bucket_m,
                    k: tile_k,
                    n: tile_n,
                    perf_profile: super::current_qnn_power_profile_id(),
                };
                let dsess = self.get_or_compile_session(dk)?;
                let scratch_arc = self.get_or_alloc_io_scratch(&pool, dk)?;
                let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
                let scratch = &mut *scratch_guard;
                let y1_t = scratch
                    .y1
                    .as_ref()
                    .ok_or_else(|| NpuError::ExecutionFailed("missing dual Y1 scratch".into()))?;
                let in_names = [c"X".as_ptr(), c"W0".as_ptr(), c"W1".as_ptr()];
                let out_names = [c"Y0".as_ptr(), c"Y1".as_ptr()];

                for kb in 0..k_tiles {
                    let k0 = kb * tile_k;
                    let ck = (k - k0).min(tile_k);
                    let x_dst = scratch.x.as_mut_slice();
                    if ck == tile_k && cm == bucket_m && k == tile_k {
                        x_dst.copy_from_slice(&x_f16[m0 * k..(m0 + cm) * k]);
                    } else {
                        if cm < bucket_m || ck < tile_k {
                            x_dst.fill(0);
                        }
                        for r in 0..cm {
                            let src = &x_f16[(m0 + r) * k + k0..(m0 + r) * k + k0 + ck];
                            x_dst[r * tile_k..r * tile_k + ck].copy_from_slice(src);
                        }
                    }

                    for nb in 0..n_tiles {
                        let w0 = &w0_cached.tiles[kb * n_tiles + nb];
                        let w1 = &w1_cached.tiles[kb * n_tiles + nb];
                        let in_vals = [
                            scratch.x.val.cast_const(),
                            w0.val.cast_const(),
                            w1.val.cast_const(),
                        ];
                        let mut out_vals = [scratch.y0.val, y1_t.val];
                        let st = unsafe {
                            (self.fns.run)(
                                dsess.session,
                                core::ptr::null(),
                                in_names.as_ptr(),
                                in_vals.as_ptr(),
                                3,
                                out_names.as_ptr(),
                                2,
                                out_vals.as_mut_ptr(),
                            )
                        };
                        self.fns.check(st, "OrtRun(QNN VTCM Dual-HMX pair)")?;
                        let n0 = nb * tile_n;
                        let cn = (n - n0).min(tile_n);
                        accum_f16_tile_into_f32(
                            scratch.y0.as_slice(),
                            tile_n,
                            &mut acc0,
                            n,
                            m0,
                            n0,
                            cm,
                            cn,
                            &mut tmp_row,
                        );
                        accum_f16_tile_into_f32(
                            y1_t.as_slice(),
                            tile_n,
                            &mut acc1,
                            n,
                            m0,
                            n0,
                            cm,
                            cn,
                            &mut tmp_row,
                        );
                    }
                }
                m0 += cm;
            }
            Ok((acc0, acc1))
        }
        #[allow(clippy::too_many_arguments)]
        fn try_run_q4_nbits(
            &self,
            x_f32: &[f32],
            w_q4_packed: &[u8],
            w_scales_f16: &[u16],
            m: usize,
            k: usize,
            n: usize,
            bs: usize,
        ) -> Result<Vec<f32>> {
            let n_blocks = k.div_ceil(bs);
            let block_bytes = (bs * 4).div_ceil(8);
            let zero_points = make_q4_zero_points(n, n_blocks);
            let b_slice = &w_q4_packed[..n * n_blocks * block_bytes];
            let s_slice = &w_scales_f16[..n * n_blocks];

            let mut out_f32 = vec![0.0f32; m * n];
            let mut row = 0;
            while row < m {
                let cm = (m - row).min(QNN_MAX_M_BUCKET);
                let bucket_m = Self::select_m_bucket(cm);
                let key = SessionKey {
                    kind: SessionKind::Q4Nbits { block_size: bs },
                    m: bucket_m,
                    k,
                    n,
                    perf_profile: super::current_qnn_power_profile_id(),
                };
                let sess = self.get_or_compile_session(key)?;

                let mut x_scratch = self.x_f16_scratch.lock().unwrap_or_else(|e| e.into_inner());
                let x_need = bucket_m * k;
                if x_scratch.len() < x_need {
                    x_scratch.resize(x_need, 0);
                }
                f32_to_f16_bits_slice(&x_f32[row * k..(row + cm) * k], &mut x_scratch[..cm * k]);
                if cm < bucket_m {
                    x_scratch[cm * k..x_need].fill(0);
                }
                let mut y_buf = vec![0u16; bucket_m * n];

                let x_val = self.make_cpu_typed_tensor(
                    x_scratch.as_ptr() as *mut c_void,
                    x_need * core::mem::size_of::<u16>(),
                    &[bucket_m as i64, k as i64],
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                )?;
                let b_val = self.make_cpu_typed_tensor(
                    b_slice.as_ptr() as *mut c_void,
                    b_slice.len(),
                    &[n as i64, n_blocks as i64, block_bytes as i64],
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
                )?;
                let s_val = self.make_cpu_typed_tensor(
                    s_slice.as_ptr() as *mut c_void,
                    core::mem::size_of_val(s_slice),
                    &[n as i64, n_blocks as i64],
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                )?;
                let zp_val = self.make_cpu_typed_tensor(
                    zero_points.as_ptr() as *mut c_void,
                    zero_points.len(),
                    &[n as i64, n_blocks.div_ceil(2) as i64],
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
                )?;
                let y_val = self.make_cpu_typed_tensor(
                    y_buf.as_mut_ptr().cast(),
                    core::mem::size_of_val(y_buf.as_slice()),
                    &[bucket_m as i64, n as i64],
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                )?;

                let in_names = [
                    c"X".as_ptr(),
                    c"B".as_ptr(),
                    c"scales".as_ptr(),
                    c"zero_points".as_ptr(),
                ];
                let in_vals = [
                    x_val.val.cast_const(),
                    b_val.val.cast_const(),
                    s_val.val.cast_const(),
                    zp_val.val.cast_const(),
                ];
                let out_names = [c"Y".as_ptr()];
                let mut out_vals = [y_val.val];
                let st = unsafe {
                    (self.fns.run)(
                        sess.session,
                        core::ptr::null(),
                        in_names.as_ptr(),
                        in_vals.as_ptr(),
                        4,
                        out_names.as_ptr(),
                        1,
                        out_vals.as_mut_ptr(),
                    )
                };
                drop(y_val);
                drop(zp_val);
                drop(s_val);
                drop(b_val);
                drop(x_val);
                drop(x_scratch);
                self.fns.check(st, "OrtRun(QNN MatMulNBits Q4)")?;
                f16_bits_to_f32_slice(&y_buf[..cm * n], &mut out_f32[row * n..(row + cm) * n]);
                row += cm;
            }
            Ok(out_f32)
        }

        #[allow(clippy::too_many_arguments)]
        fn try_run_q8_w8a8(
            &self,
            x_f32: &[f32],
            w_q8: &[i8],
            w_scales_f16: &[u16],
            m: usize,
            k: usize,
            n: usize,
            bs: usize,
        ) -> Result<Vec<f32>> {
            let (w_q_kn, w_scale_n) = pack_w8_weights_per_channel_kn(w_q8, w_scales_f16, k, n, bs)?;
            let mut out_f32 = vec![0.0f32; m * n];
            let mut row = 0;
            while row < m {
                let cm = (m - row).min(QNN_MAX_M_BUCKET);
                let bucket_m = Self::select_m_bucket(cm);
                let key = SessionKey {
                    kind: SessionKind::Q8W8a8,
                    m: bucket_m,
                    k,
                    n,
                    perf_profile: super::current_qnn_power_profile_id(),
                };
                let sess = self.get_or_compile_session(key)?;
                let (x_q, x_scale) = quantize_activations_per_row_i8(
                    &x_f32[row * k..(row + cm) * k],
                    cm,
                    bucket_m,
                    k,
                );
                let mut y_buf = vec![0u16; bucket_m * n];

                let xq_val = self.make_cpu_typed_tensor(
                    x_q.as_ptr() as *mut c_void,
                    x_q.len(),
                    &[bucket_m as i64, k as i64],
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8,
                )?;
                let xs_val = self.make_cpu_typed_tensor(
                    x_scale.as_ptr() as *mut c_void,
                    core::mem::size_of_val(x_scale.as_slice()),
                    &[bucket_m as i64],
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                )?;
                let wq_val = self.make_cpu_typed_tensor(
                    w_q_kn.as_ptr() as *mut c_void,
                    w_q_kn.len(),
                    &[k as i64, n as i64],
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8,
                )?;
                let ws_val = self.make_cpu_typed_tensor(
                    w_scale_n.as_ptr() as *mut c_void,
                    core::mem::size_of_val(w_scale_n.as_slice()),
                    &[n as i64],
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                )?;
                let y_val = self.make_cpu_typed_tensor(
                    y_buf.as_mut_ptr().cast(),
                    core::mem::size_of_val(y_buf.as_slice()),
                    &[bucket_m as i64, n as i64],
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                )?;

                let in_names = [
                    c"X_q".as_ptr(),
                    c"X_scale".as_ptr(),
                    c"W_q".as_ptr(),
                    c"W_scale".as_ptr(),
                ];
                let in_vals = [
                    xq_val.val.cast_const(),
                    xs_val.val.cast_const(),
                    wq_val.val.cast_const(),
                    ws_val.val.cast_const(),
                ];
                let out_names = [c"Y".as_ptr()];
                let mut out_vals = [y_val.val];
                let st = unsafe {
                    (self.fns.run)(
                        sess.session,
                        core::ptr::null(),
                        in_names.as_ptr(),
                        in_vals.as_ptr(),
                        4,
                        out_names.as_ptr(),
                        1,
                        out_vals.as_mut_ptr(),
                    )
                };
                drop(y_val);
                drop(ws_val);
                drop(wq_val);
                drop(xs_val);
                drop(xq_val);
                self.fns.check(st, "OrtRun(QNN W8A8 MatMul)")?;
                f16_bits_to_f32_slice(&y_buf[..cm * n], &mut out_f32[row * n..(row + cm) * n]);
                row += cm;
            }
            Ok(out_f32)
        }
    }

    impl GemmExecutor for OrtQnnHtpExecutor {
        fn name(&self) -> &'static str {
            "qualcomm-qnn-htp-ort"
        }

        fn supports_dtype(&self, dtype: DType) -> bool {
            matches!(dtype, DType::F16 | DType::Q8_0 | DType::Q4_0)
        }

        fn supports_f16_gemm(&self) -> bool {
            true
        }

        fn supports_quantized_gemm(&self, dtype: DType) -> bool {
            if !quant_graphs_enabled() {
                return false;
            }
            match dtype {
                DType::Q4_0 => !self.quant_q4_unsupported.load(Ordering::Relaxed),
                DType::Q8_0 => !self.quant_q8_unsupported.load(Ordering::Relaxed),
                _ => false,
            }
        }

        fn gemm_f32_with_q4_weights(
            &self,
            x_f32: &[f32],
            w_q4_packed: &[u8],
            w_scales_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
            block_size: usize,
        ) -> Result<Vec<f32>> {
            if x_f32.len() < batch * cols {
                return Err(NpuError::ShapeMismatch(format!(
                    "x_f32 len {} < batch*cols ({batch}*{cols})",
                    x_f32.len()
                )));
            }
            if batch == 0 || cols == 0 || rows == 0 {
                return Ok(Vec::new());
            }
            let bs = block_size.max(16);
            let n_blocks = cols.div_ceil(bs);
            let block_bytes = (bs * 4).div_ceil(8);
            if w_q4_packed.len() < rows * n_blocks * block_bytes
                || w_scales_f16.len() < rows * n_blocks
            {
                return Err(NpuError::ShapeMismatch(format!(
                    "Q4 weight/scale buffer too small for [{rows}x{cols}] block_size={bs}"
                )));
            }
            if quant_graphs_enabled() && !self.quant_q4_unsupported.load(Ordering::Relaxed) {
                match self.try_run_q4_nbits(x_f32, w_q4_packed, w_scales_f16, batch, cols, rows, bs)
                {
                    Ok(out) => return Ok(out),
                    Err(e @ NpuError::ShapeMismatch(_)) => return Err(e),
                    Err(e) => {
                        if !self.quant_q4_unsupported.swap(true, Ordering::Relaxed) {
                            tracing::warn!(
                                "QNN HTP rejected native MatMulNBits Q4 graph ({e}); falling back to FP16 dequant path"
                            );
                        }
                    }
                }
            }
            let w_kn = dequant_q4_packed_to_f16_kn(w_q4_packed, w_scales_f16, cols, rows, bs)?;
            self.gemm_f32_with_f16_weights(x_f32, &w_kn, batch, cols, rows)
        }

        fn gemm_f32_with_q8_weights(
            &self,
            x_f32: &[f32],
            w_q8: &[i8],
            w_scales_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
            block_size: usize,
        ) -> Result<Vec<f32>> {
            if x_f32.len() < batch * cols {
                return Err(NpuError::ShapeMismatch(format!(
                    "x_f32 len {} < batch*cols ({batch}*{cols})",
                    x_f32.len()
                )));
            }
            if batch == 0 || cols == 0 || rows == 0 {
                return Ok(Vec::new());
            }
            let bs = block_size.max(16);
            let n_blocks = cols.div_ceil(bs);
            if w_q8.len() < rows * cols || w_scales_f16.len() < rows * n_blocks {
                return Err(NpuError::ShapeMismatch(format!(
                    "Q8 weight/scale buffer too small for [{rows}x{cols}] block_size={bs}"
                )));
            }
            // `build_w8a8_matmul_model` uses per-channel (`axis=1`) weight scales; bypass lossy
            // requantization for block-quantized inputs (`n_blocks > 1`) to preserve exact parity.
            if n_blocks == 1
                && quant_graphs_enabled()
                && !self.quant_q8_unsupported.load(Ordering::Relaxed)
            {
                match self.try_run_q8_w8a8(x_f32, w_q8, w_scales_f16, batch, cols, rows, bs) {
                    Ok(out) => return Ok(out),
                    Err(e @ NpuError::ShapeMismatch(_)) => return Err(e),
                    Err(e) => {
                        if !self.quant_q8_unsupported.swap(true, Ordering::Relaxed) {
                            tracing::warn!(
                                "QNN HTP rejected native W8A8 graph ({e}); falling back to FP16 dequant path"
                            );
                        }
                    }
                }
            }
            let w_kn = dequant_q8_to_f16_kn(w_q8, w_scales_f16, cols, rows, bs)?;
            self.gemm_f32_with_f16_weights(x_f32, &w_kn, batch, cols, rows)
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
            let need = batch * cols;
            if x_f32.len() < need {
                return Err(NpuError::ShapeMismatch(format!(
                    "x_f32 len {} < batch*cols ({batch}*{cols})",
                    x_f32.len()
                )));
            }
            if need == 0 || rows == 0 {
                return Ok(Vec::new());
            }
            let mut x_scratch = self.x_f16_scratch.lock().unwrap_or_else(|e| e.into_inner());
            if x_scratch.len() < need {
                x_scratch.resize(need, 0);
            }
            f32_to_f16_bits_slice(&x_f32[..need], &mut x_scratch[..need]);
            self.execute_f32_out(&x_scratch[..need], w_kn_f16, batch, cols, rows)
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
            let need = batch * cols;
            if x_f32.len() < need {
                return Err(NpuError::ShapeMismatch(format!(
                    "x_f32 len {} < batch*cols ({batch}*{cols})",
                    x_f32.len()
                )));
            }
            if need == 0 || rows == 0 {
                return Ok((Vec::new(), Vec::new()));
            }
            let mut x_scratch = self.x_f16_scratch.lock().unwrap_or_else(|e| e.into_inner());
            if x_scratch.len() < need {
                x_scratch.resize(need, 0);
            }
            f32_to_f16_bits_slice(&x_f32[..need], &mut x_scratch[..need]);
            self.execute_dual_f32_out(&x_scratch[..need], w0_kn_f16, w1_kn_f16, batch, cols, rows)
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
    use dubu_core::core::{f16_bits_to_f32, f32_to_f16_bits};
    use std::collections::HashMap;

    #[test]
    fn qnn_quant_env_var_gating() {
        assert!(quant_graphs_enabled_from_val(None));
        assert!(quant_graphs_enabled_from_val(Some("")));
        assert!(quant_graphs_enabled_from_val(Some("1")));
        assert!(quant_graphs_enabled_from_val(Some("true")));
        assert!(!quant_graphs_enabled_from_val(Some("0")));
    }

    #[test]
    fn qnn_quantized_session_key_caching_distinguishes_kind_and_block_size() {
        let mut cache = HashMap::new();
        let k_single = QnnSessionKey {
            kind: QnnSessionKind::Single,
            m: 64,
            k: 1024,
            n: 1024,
            perf_profile: 2,
        };
        let k_q4_32 = QnnSessionKey {
            kind: QnnSessionKind::Q4Nbits { block_size: 32 },
            m: 64,
            k: 1024,
            n: 1024,
            perf_profile: 2,
        };
        let k_q4_64 = QnnSessionKey {
            kind: QnnSessionKind::Q4Nbits { block_size: 64 },
            m: 64,
            k: 1024,
            n: 1024,
            perf_profile: 2,
        };
        let k_q8 = QnnSessionKey {
            kind: QnnSessionKind::Q8W8a8,
            m: 64,
            k: 1024,
            n: 1024,
            perf_profile: 2,
        };
        cache.insert(k_single, "single");
        cache.insert(k_q4_32, "q4_32");
        cache.insert(k_q4_64, "q4_64");
        cache.insert(k_q8, "q8");
        assert_eq!(cache.len(), 4);
        assert_eq!(cache.get(&k_q4_32), Some(&"q4_32"));
        assert_eq!(cache.get(&k_q4_64), Some(&"q4_64"));
        assert_eq!(cache.get(&k_q8), Some(&"q8"));

        let k_single_eco = QnnSessionKey {
            perf_profile: 0,
            ..k_single
        };
        let k_single_maxperf = QnnSessionKey {
            perf_profile: 3,
            ..k_single
        };
        assert_ne!(k_single_eco, k_single_maxperf);
        assert_ne!(
            qnn_power_profile_tag(k_single_eco.perf_profile),
            qnn_power_profile_tag(k_single_maxperf.perf_profile)
        );
        assert_eq!(cache.get(&k_single_eco), None);
        assert_eq!(cache.get(&k_single_maxperf), None);
    }

    #[test]
    fn qnn_q4_dequant_fallback_and_zero_points_math_parity() {
        let (m, k, n, bs) = (4usize, 64usize, 8usize, 32usize);
        let n_blocks = k.div_ceil(bs);
        let block_bytes = (bs * 4).div_ceil(8);
        let mut w_q4_packed = vec![0u8; n * n_blocks * block_bytes];
        let mut w_scales_f16 = vec![0u16; n * n_blocks];
        let mut w_ref = vec![0.0f64; k * n];

        for r in 0..n {
            for b in 0..n_blocks {
                let s = 0.02 + ((r * 3 + b) % 7) as f32 * 0.005;
                let s_bits = f32_to_f16_bits(s);
                let s_f32 = f16_bits_to_f32(s_bits);
                w_scales_f16[r * n_blocks + b] = s_bits;
                for i in 0..bs {
                    let q_u4 = ((r * 5 + b * 11 + i * 3) % 16) as u8;
                    let idx = (r * n_blocks + b) * block_bytes + (i / 2);
                    if i % 2 == 0 {
                        w_q4_packed[idx] |= q_u4;
                    } else {
                        w_q4_packed[idx] |= q_u4 << 4;
                    }
                    w_ref[(b * bs + i) * n + r] = (s_f32 * ((q_u4 as i32 - 8) as f32)) as f64;
                }
            }
        }

        let zp = make_q4_zero_points(n, n_blocks);
        assert_eq!(zp.len(), n * n_blocks.div_ceil(2));
        assert!(zp.iter().all(|&b| b == 0x88));

        let w_kn_f16 = dequant_q4_packed_to_f16_kn(&w_q4_packed, &w_scales_f16, k, n, bs).unwrap();
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.05)
            .collect();

        for i in 0..m {
            for j in 0..n {
                let mut acc_ref = 0.0f64;
                let mut acc_f16 = 0.0f64;
                for c in 0..k {
                    acc_ref += x[i * k + c] as f64 * w_ref[c * n + j];
                    acc_f16 += x[i * k + c] as f64 * f16_bits_to_f32(w_kn_f16[c * n + j]) as f64;
                }
                assert!(
                    (acc_ref - acc_f16).abs() < 1e-3,
                    "Q4 fallback parity mismatch at ({i},{j}): ref={acc_ref} got={acc_f16}"
                );
            }
        }
    }

    #[test]
    fn qnn_q8_dequant_fallback_and_w8a8_packing_math_parity() {
        let (m, k, n, bs) = (4usize, 64usize, 8usize, 32usize);
        let n_blocks = k.div_ceil(bs);
        let mut w_q8 = vec![0i8; n * k];
        let mut w_scales_f16 = vec![0u16; n * n_blocks];
        let mut w_ref = vec![0.0f64; k * n];

        for r in 0..n {
            for b in 0..n_blocks {
                let s = 0.015 + ((r * 2 + b) % 5) as f32 * 0.004;
                let s_bits = f32_to_f16_bits(s);
                let s_f32 = f16_bits_to_f32(s_bits);
                w_scales_f16[r * n_blocks + b] = s_bits;
                for i in 0..bs {
                    let q = (((r * 17 + b * 29 + i * 7) % 127) as i32 - 63) as i8;
                    w_q8[r * k + b * bs + i] = q;
                    w_ref[(b * bs + i) * n + r] = (s_f32 * q as f32) as f64;
                }
            }
        }

        let w_kn_f16 = dequant_q8_to_f16_kn(&w_q8, &w_scales_f16, k, n, bs).unwrap();
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 19 + 5) % 29) as f32 - 14.0) * 0.04)
            .collect();

        // Exact block-dequant fallback parity.
        for i in 0..m {
            for j in 0..n {
                let mut acc_ref = 0.0f64;
                let mut acc_f16 = 0.0f64;
                for c in 0..k {
                    acc_ref += x[i * k + c] as f64 * w_ref[c * n + j];
                    acc_f16 += x[i * k + c] as f64 * f16_bits_to_f32(w_kn_f16[c * n + j]) as f64;
                }
                assert!(
                    (acc_ref - acc_f16).abs() < 2e-3,
                    "Q8 fallback parity mismatch at ({i},{j}): ref={acc_ref} got={acc_f16}"
                );
            }
        }

        // Per-channel W8A8 packing math parity (both block-quantized and exact single-block).
        let (x_q, x_s) = quantize_activations_per_row_i8(&x, m, 32, k);
        assert_eq!(x_q.len(), 32 * k);
        assert_eq!(x_s.len(), 32);
        assert!(x_s[m..].iter().all(|&s| s == 0));

        let (w_q_kn, w_s_n) =
            pack_w8_weights_per_channel_kn(&w_q8, &w_scales_f16, k, n, bs).unwrap();
        let mut max_err = 0.0f64;
        for i in 0..m {
            let sx = f16_bits_to_f32(x_s[i]) as f64;
            for j in 0..n {
                let sw = f16_bits_to_f32(w_s_n[j]) as f64;
                let mut acc_ref = 0.0f64;
                let mut acc_q8 = 0.0f64;
                for c in 0..k {
                    acc_ref += x[i * k + c] as f64 * w_ref[c * n + j];
                    acc_q8 += (x_q[i * k + c] as f64 * sx) * (w_q_kn[c * n + j] as f64 * sw);
                }
                max_err = max_err.max((acc_ref - acc_q8).abs());
            }
        }
        assert!(
            max_err < 0.15,
            "W8A8 packing max_err={max_err:.5} exceeded tolerance"
        );

        // Single-block (per-channel) weight scales must pass through untouched.
        let one_block_scales: Vec<u16> = (0..n)
            .map(|r| f32_to_f16_bits(0.02 + r as f32 * 0.003))
            .collect();
        let (wq_pc, ws_pc) =
            pack_w8_weights_per_channel_kn(&w_q8, &one_block_scales, k, n, k).unwrap();
        assert_eq!(ws_pc, one_block_scales);
        for c in 0..k {
            for r in 0..n {
                assert_eq!(wq_pc[c * n + r], w_q8[r * k + c]);
            }
        }
    }
}
