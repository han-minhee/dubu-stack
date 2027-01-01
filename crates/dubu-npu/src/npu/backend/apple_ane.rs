//! Apple Silicon Neural Engine (`CoreML` / `MILSpec` v7 + 64B-aligned `IOSurface`) executor.
//!
//! - Cross-platform pure-Rust `CoreML.Specification.Model` (`specificationVersion = 7`,
//!   `MLProgram` `CoreML6` opset) FP16 `matmul` & `dual_matmul` protobuf builder (zero Python).
//! - On macOS (`target_os = "macos"`), [`AppleAneCoreMlExecutor`] compiles `.mlmodel` -> `.mlmodelc`
//!   in-process via `CoreML.framework`, persists compiled `.mlmodelc` artifacts under
//!   `<ArtifactCache>/coreml/`, caches byte-bounded `IOSurface`-backed execution plans with
//!   `MLPredictionOptions.outputBackings`, and implements [`crate::npu::backend::GemmExecutor`].

/// Standard static sequence-length buckets for CoreML / Apple Neural Engine `.mlmodelc` functions.
pub const ANE_STATIC_BUCKETS: &[usize] = &[1, 64, 128];

/// Required byte alignment per row for zero-copy `IOSurface` <-> ANE / Metal buffer sharing.
pub const IOSURFACE_ROW_ALIGN_BYTES: usize = 64;

/// Maximum 2D `IOSurface` width/height on Apple Silicon (`IOSurfaceGetPropertyMaximum` = 16384;
/// max `bytesPerRow` = 32768 = 16384 FP16 elements). Projections exceeding this bound along `K`
/// or `N` (e.g. Gemma-4-31B `inter = 21504`) are tiled evenly into `<= 16384` sub-plans.
pub const ANE_MAX_SURFACE_DIM: usize = 16384;

/// Maximum token-batch (`M`) tile dispatched per CoreML ANE plan.
///
/// Matches the Intel NPU and Qualcomm HTP caps so long prompts (`M = 490+`) chunk cleanly into
/// reusable `.mlmodelc` plans instead of sending oversized graphs that can stall `ANE_ProgramSendRequest`.
pub const ANE_MAX_M_TILE: usize = 256;

/// Split `dim` into balanced `(offset, len)` tiles each `<= max_tile`.
///
/// Using balanced splits ensures common LLM dimensions such as `21504` (`2 × 10752`) or `28672`
/// (`2 × 14336`) reuse a single compiled `.mlmodelc` plan rather than compiling two distinct shapes.
pub fn ane_tile_ranges(dim: usize, max_tile: usize) -> Vec<(usize, usize)> {
    crate::npu::backend::balanced_tile_ranges(dim, max_tile)
}

/// CoreML `ArrayFeatureType.ArrayDataType.FLOAT16`.
const COREML_ARRAY_DTYPE_FLOAT16: u64 = 65552;
/// CoreML `MILSpec.DataType.BOOL`.
const MIL_DTYPE_BOOL: u64 = 1;
/// CoreML `MILSpec.DataType.FLOAT16`.
const MIL_DTYPE_FLOAT16: u64 = 10;

/// Compute the `IOSurface`-aligned row stride in bytes for `cols` elements of `elem_bytes` each.
pub fn ane_aligned_stride(cols: usize, elem_bytes: usize) -> usize {
    let raw = cols.saturating_mul(elem_bytes);
    let rem = raw % IOSURFACE_ROW_ALIGN_BYTES;
    if rem == 0 {
        raw.max(IOSURFACE_ROW_ALIGN_BYTES)
    } else {
        raw + (IOSURFACE_ROW_ALIGN_BYTES - rem)
    }
}

/// Select the smallest static CoreML ANE prefill/decode bucket `>= seq_len`.
pub fn select_ane_bucket(seq_len: usize) -> Option<usize> {
    ANE_STATIC_BUCKETS.iter().copied().find(|&b| b >= seq_len)
}

/// Surface slot indices matching `dubu_ane_surface_metal_texture` in `apple_ane_bridge.m`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AneSurfaceSlot {
    X = 0,
    W0 = 1,
    Y0 = 2,
    W1 = 3,
    Y1 = 4,
}

/// Reusable host scratch buffers for ANE tile extraction, FP16 conversion, and dequantization.
#[cfg(any(test, target_os = "macos"))]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Default)]
struct AneConversionScratch {
    w0_f16: Vec<u16>,
    w1_f16: Vec<u16>,
    dequant_w_f16: Vec<u16>,
    x_f32: Vec<f32>,
    y0_f32: Vec<f32>,
    y1_f32: Vec<f32>,
}

#[cfg(any(test, target_os = "macos"))]
impl AneConversionScratch {
    fn copy_tile_into<T: Copy>(
        dst: &mut Vec<T>,
        src: &[T],
        src_cols: usize,
        r0: usize,
        r_len: usize,
        c0: usize,
        c_len: usize,
    ) {
        dst.clear();
        let needed = r_len * c_len;
        if dst.capacity() < needed {
            dst.reserve(needed);
        }
        for r in r0..r0 + r_len {
            let base = r * src_cols + c0;
            dst.extend_from_slice(&src[base..base + c_len]);
        }
    }

    fn resize_zeroed<T: Copy + Default>(dst: &mut Vec<T>, needed: usize) {
        dst.clear();
        if dst.capacity() < needed {
            dst.reserve(needed);
        }
        dst.resize(needed, T::default());
    }
}

// ============================================================================
// Pure-Rust CoreML MLProgram (MILSpec v7 / CoreML6) Protobuf Builder
// ============================================================================

fn push_varint(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        if val == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn push_tag(out: &mut Vec<u8>, field: u32, wire: u32) {
    push_varint(out, ((field as u64) << 3) | (wire as u64));
}

fn push_u64(out: &mut Vec<u8>, field: u32, val: u64) {
    push_tag(out, field, 0);
    push_varint(out, val);
}

fn push_bytes(out: &mut Vec<u8>, field: u32, data: &[u8]) {
    push_tag(out, field, 2);
    push_varint(out, data.len() as u64);
    out.extend_from_slice(data);
}

fn push_str(out: &mut Vec<u8>, field: u32, s: &str) {
    push_bytes(out, field, s.as_bytes());
}

fn encode_feature_desc_2d(name: &str, d0: usize, d1: usize, dtype: u64) -> Vec<u8> {
    let mut arr = Vec::new();
    push_u64(&mut arr, 1, d0 as u64);
    push_u64(&mut arr, 1, d1 as u64);
    push_u64(&mut arr, 2, dtype);

    let mut ftype = Vec::new();
    push_bytes(&mut ftype, 5, &arr); // FeatureType.multiArrayType = 5

    let mut fdesc = Vec::new();
    push_str(&mut fdesc, 1, name);
    push_bytes(&mut fdesc, 3, &ftype); // FeatureDescription.type = 3
    fdesc
}

fn encode_mil_tensor_type(mil_dtype: u64, dims: &[usize]) -> Vec<u8> {
    let mut tt = Vec::new();
    push_u64(&mut tt, 1, mil_dtype);
    push_u64(&mut tt, 2, dims.len() as u64);
    for &d in dims {
        let mut cd = Vec::new();
        push_u64(&mut cd, 1, d as u64); // ConstantDimension.size = 1
        let mut dim = Vec::new();
        push_bytes(&mut dim, 1, &cd); // Dimension.constant = 1
        push_bytes(&mut tt, 3, &dim); // TensorType.dimensions = 3
    }
    let mut vt = Vec::new();
    push_bytes(&mut vt, 1, &tt); // ValueType.tensorType = 1
    vt
}

fn encode_named_value_type(name: &str, mil_dtype: u64, dims: &[usize]) -> Vec<u8> {
    let vt = encode_mil_tensor_type(mil_dtype, dims);
    let mut nvt = Vec::new();
    push_str(&mut nvt, 1, name);
    push_bytes(&mut nvt, 2, &vt);
    nvt
}

fn encode_name_arg(key: &str, sym: &str) -> Vec<u8> {
    let mut bind = Vec::new();
    push_str(&mut bind, 1, sym); // Binding.name = 1
    let mut arg = Vec::new();
    push_bytes(&mut arg, 1, &bind); // Argument.arguments = 1
    let mut entry = Vec::new();
    push_str(&mut entry, 1, key);
    push_bytes(&mut entry, 2, &arg);
    entry
}

fn encode_bool_const_arg(key: &str, val: bool) -> Vec<u8> {
    let mut bools = Vec::new();
    push_u64(&mut bools, 1, u64::from(val)); // RepeatedBooleans.values = 1
    let mut tv = Vec::new();
    push_bytes(&mut tv, 3, &bools); // TensorValue.booleans = 3
    let vt = encode_mil_tensor_type(MIL_DTYPE_BOOL, &[]);
    let mut imm = Vec::new();
    push_bytes(&mut imm, 1, &tv); // ImmediateValue.tensor = 1
    let mut val_msg = Vec::new();
    push_bytes(&mut val_msg, 2, &vt); // Value.type = 2
    push_bytes(&mut val_msg, 3, &imm); // Value.immediateValue = 3
    let mut bind = Vec::new();
    push_bytes(&mut bind, 2, &val_msg); // Binding.value = 2
    let mut arg = Vec::new();
    push_bytes(&mut arg, 1, &bind);
    let mut entry = Vec::new();
    push_str(&mut entry, 1, key);
    push_bytes(&mut entry, 2, &arg);
    entry
}

fn encode_matmul_op(x_name: &str, w_name: &str, y_name: &str, m: usize, n: usize) -> Vec<u8> {
    let mut op = Vec::new();
    push_str(&mut op, 1, "matmul");
    push_bytes(&mut op, 2, &encode_name_arg("x", x_name));
    push_bytes(&mut op, 2, &encode_name_arg("y", w_name));
    push_bytes(&mut op, 2, &encode_bool_const_arg("transpose_x", false));
    push_bytes(&mut op, 2, &encode_bool_const_arg("transpose_y", false));
    push_bytes(
        &mut op,
        3,
        &encode_named_value_type(y_name, MIL_DTYPE_FLOAT16, &[m, n]),
    );
    op
}

/// Build a CoreML `MLProgram` (`specificationVersion = 7`, `CoreML6` MIL opset) `.mlmodel`
/// computing `Y[m, n] = X[m, k] * W[k, n]` in native `FLOAT16` with dynamic runtime weights.
pub fn build_coreml_fp16_matmul_model(m: usize, k: usize, n: usize) -> Vec<u8> {
    let op = encode_matmul_op("X", "W", "Y", m, n);

    let mut blk = Vec::new();
    push_str(&mut blk, 2, "Y");
    push_bytes(&mut blk, 3, &op);

    let mut bspec = Vec::new();
    push_str(&mut bspec, 1, "CoreML6");
    push_bytes(&mut bspec, 2, &blk);

    let mut func = Vec::new();
    push_bytes(
        &mut func,
        1,
        &encode_named_value_type("X", MIL_DTYPE_FLOAT16, &[m, k]),
    );
    push_bytes(
        &mut func,
        1,
        &encode_named_value_type("W", MIL_DTYPE_FLOAT16, &[k, n]),
    );
    push_str(&mut func, 2, "CoreML6");
    push_bytes(&mut func, 3, &bspec);

    let mut fentry = Vec::new();
    push_str(&mut fentry, 1, "main");
    push_bytes(&mut fentry, 2, &func);

    let mut prog = Vec::new();
    push_u64(&mut prog, 1, 1);
    push_bytes(&mut prog, 2, &fentry);

    let mut desc = Vec::new();
    push_bytes(
        &mut desc,
        1,
        &encode_feature_desc_2d("X", m, k, COREML_ARRAY_DTYPE_FLOAT16),
    );
    push_bytes(
        &mut desc,
        1,
        &encode_feature_desc_2d("W", k, n, COREML_ARRAY_DTYPE_FLOAT16),
    );
    push_bytes(
        &mut desc,
        10,
        &encode_feature_desc_2d("Y", m, n, COREML_ARRAY_DTYPE_FLOAT16),
    );

    let mut model = Vec::new();
    push_u64(&mut model, 1, 7); // specificationVersion = 7 (FP16 multiarray I/O)
    push_bytes(&mut model, 2, &desc);
    push_bytes(&mut model, 502, &prog); // mlProgram = 502
    model
}

/// Build a CoreML `MLProgram` (`specificationVersion = 7`, `CoreML6` MIL opset) `.mlmodel`
/// computing dual shared-input FP16 projections: `Y0 = X * W0` and `Y1 = X * W1`.
pub fn build_coreml_fp16_dual_matmul_model(m: usize, k: usize, n: usize) -> Vec<u8> {
    let op0 = encode_matmul_op("X", "W0", "Y0", m, n);
    let op1 = encode_matmul_op("X", "W1", "Y1", m, n);

    let mut blk = Vec::new();
    push_str(&mut blk, 2, "Y0");
    push_str(&mut blk, 2, "Y1");
    push_bytes(&mut blk, 3, &op0);
    push_bytes(&mut blk, 3, &op1);

    let mut bspec = Vec::new();
    push_str(&mut bspec, 1, "CoreML6");
    push_bytes(&mut bspec, 2, &blk);

    let mut func = Vec::new();
    push_bytes(
        &mut func,
        1,
        &encode_named_value_type("X", MIL_DTYPE_FLOAT16, &[m, k]),
    );
    push_bytes(
        &mut func,
        1,
        &encode_named_value_type("W0", MIL_DTYPE_FLOAT16, &[k, n]),
    );
    push_bytes(
        &mut func,
        1,
        &encode_named_value_type("W1", MIL_DTYPE_FLOAT16, &[k, n]),
    );
    push_str(&mut func, 2, "CoreML6");
    push_bytes(&mut func, 3, &bspec);

    let mut fentry = Vec::new();
    push_str(&mut fentry, 1, "main");
    push_bytes(&mut fentry, 2, &func);

    let mut prog = Vec::new();
    push_u64(&mut prog, 1, 1);
    push_bytes(&mut prog, 2, &fentry);

    let mut desc = Vec::new();
    push_bytes(
        &mut desc,
        1,
        &encode_feature_desc_2d("X", m, k, COREML_ARRAY_DTYPE_FLOAT16),
    );
    push_bytes(
        &mut desc,
        1,
        &encode_feature_desc_2d("W0", k, n, COREML_ARRAY_DTYPE_FLOAT16),
    );
    push_bytes(
        &mut desc,
        1,
        &encode_feature_desc_2d("W1", k, n, COREML_ARRAY_DTYPE_FLOAT16),
    );
    push_bytes(
        &mut desc,
        10,
        &encode_feature_desc_2d("Y0", m, n, COREML_ARRAY_DTYPE_FLOAT16),
    );
    push_bytes(
        &mut desc,
        10,
        &encode_feature_desc_2d("Y1", m, n, COREML_ARRAY_DTYPE_FLOAT16),
    );

    let mut model = Vec::new();
    push_u64(&mut model, 1, 7);
    push_bytes(&mut model, 2, &desc);
    push_bytes(&mut model, 502, &prog);
    model
}

// ============================================================================
// macOS CoreML / Apple Neural Engine GemmExecutor
// ============================================================================

#[cfg(target_os = "macos")]
pub mod macos_coreml {
    use std::collections::{HashMap, VecDeque};
    use std::ffi::{CStr, CString};
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};

    use half::f16;
    use rayon::prelude::*;

    use crate::npu::backend::GemmExecutor;
    use crate::npu::cache::ArtifactCache;
    use crate::npu::error::{NpuError, Result};
    use dubu_core::core::DType;

    use super::{
        AneConversionScratch, AneSurfaceSlot, ane_aligned_stride,
        build_coreml_fp16_dual_matmul_model, build_coreml_fp16_matmul_model,
    };

    #[repr(C)]
    struct DubuAneCompiledPlan {
        _private: [u8; 0],
    }

    unsafe extern "C" {
        fn dubu_ane_plan_create(
            mlmodel_bytes: *const u8,
            mlmodel_len: usize,
            cache_dir_utf8: *const core::ffi::c_char,
            cache_key_utf8: *const core::ffi::c_char,
            m: i64,
            k: i64,
            n: i64,
            is_dual: i32,
            compute_units_mode: i32,
            out_cache_hit: *mut i32,
            err_buf: *mut core::ffi::c_char,
            err_cap: usize,
        ) -> *mut DubuAneCompiledPlan;

        fn dubu_ane_plan_destroy(plan: *mut DubuAneCompiledPlan);

        fn dubu_ane_plan_run_f16(
            plan: *mut DubuAneCompiledPlan,
            x_f16: *const u16,
            w_f16: *const u16,
            y_f16: *mut u16,
            err_buf: *mut core::ffi::c_char,
            err_cap: usize,
        ) -> i32;

        fn dubu_ane_plan_run_f32_f16(
            plan: *mut DubuAneCompiledPlan,
            x_f32: *const f32,
            w_f16: *const u16,
            y_f32: *mut f32,
            err_buf: *mut core::ffi::c_char,
            err_cap: usize,
        ) -> i32;

        fn dubu_ane_plan_run_f32_f16_resident_w(
            plan: *mut DubuAneCompiledPlan,
            x_f32: *const f32,
            y_f32: *mut f32,
            err_buf: *mut core::ffi::c_char,
            err_cap: usize,
        ) -> i32;

        fn dubu_ane_plan_run_dual_f32_f16(
            plan: *mut DubuAneCompiledPlan,
            x_f32: *const f32,
            w0_f16: *const u16,
            w1_f16: *const u16,
            y0_f32: *mut f32,
            y1_f32: *mut f32,
            err_buf: *mut core::ffi::c_char,
            err_cap: usize,
        ) -> i32;

        fn dubu_ane_plan_preferred_device(
            plan: *mut DubuAneCompiledPlan,
            out_buf: *mut core::ffi::c_char,
            out_cap: usize,
        ) -> i32;

        fn dubu_ane_surface_metal_texture(
            plan: *mut DubuAneCompiledPlan,
            mtl_device_ptr: *mut core::ffi::c_void,
            slot: i32,
        ) -> *mut core::ffi::c_void;

        fn dubu_ane_release_objc_object(obj: *mut core::ffi::c_void);
    }

    /// RAII wrapper for a zero-copy `id<MTLTexture>` backed by a compiled ANE plan's `IOSurface`.
    /// Releases the retained Objective-C texture via `dubu_ane_release_objc_object` on drop.
    pub struct AneMetalSurfaceBinding {
        texture_ptr: *mut core::ffi::c_void,
        slot: AneSurfaceSlot,
    }

    // SAFETY: Retained `id<MTLTexture>` pointers are thread-safe to transfer and release.
    unsafe impl Send for AneMetalSurfaceBinding {}
    unsafe impl Sync for AneMetalSurfaceBinding {}

    impl AneMetalSurfaceBinding {
        /// Wrap a `+1` retained `id<MTLTexture>` pointer returned by
        /// `dubu_ane_surface_metal_texture`. Returns `None` when null.
        ///
        /// # Safety
        /// `texture_ptr` must be null or a `+1` retained Objective-C object compatible with `CFRelease`.
        pub unsafe fn from_raw(
            texture_ptr: *mut core::ffi::c_void,
            slot: AneSurfaceSlot,
        ) -> Option<Self> {
            if texture_ptr.is_null() {
                None
            } else {
                Some(Self { texture_ptr, slot })
            }
        }

        pub fn as_raw_texture(&self) -> *mut core::ffi::c_void {
            self.texture_ptr
        }

        pub fn slot(&self) -> AneSurfaceSlot {
            self.slot
        }
    }

    impl Drop for AneMetalSurfaceBinding {
        fn drop(&mut self) {
            if !self.texture_ptr.is_null() {
                // SAFETY: `texture_ptr` holds a `+1` retain from `dubu_ane_surface_metal_texture`.
                unsafe { dubu_ane_release_objc_object(self.texture_ptr) };
                self.texture_ptr = core::ptr::null_mut();
            }
        }
    }

    const MAX_CACHED_PLANS: usize = 64;
    const MAX_CACHED_SURFACE_BYTES: usize = 512 * 1024 * 1024;

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct ResidentWeightKey {
        ptr: usize,
        cols: usize,
        rows: usize,
        len: usize,
        h0: u64,
        h1: u64,
    }

    fn resident_weight_key_matches_header(
        key: ResidentWeightKey,
        w: &[u16],
        cols: usize,
        rows: usize,
    ) -> bool {
        key.ptr == w.as_ptr() as usize && key.cols == cols && key.rows == rows && key.len == w.len()
    }

    fn resident_weight_key(w: &[u16], cols: usize, rows: usize) -> ResidentWeightKey {
        // Full-slice 128-bit digest (dual independent FNV-1a/splitmix lanes) so mutated or
        // address-reused weight buffers never alias a stale resident IOSurface.
        let mut h0: u64 = 0xcbf2_9ce4_8422_2325 ^ (cols as u64).rotate_left(17);
        let mut h1: u64 = 0x9e37_79b9_7f4a_7c15 ^ (rows as u64).rotate_left(31);
        let mut chunks = w.chunks_exact(4);
        for c in chunks.by_ref() {
            let word = (c[0] as u64)
                | ((c[1] as u64) << 16)
                | ((c[2] as u64) << 32)
                | ((c[3] as u64) << 48);
            h0 = (h0 ^ word).wrapping_mul(0x0100_0000_01b3);
            h1 = (h1 ^ word.rotate_left(23)).wrapping_mul(0x94d0_49bb_1331_11eb);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut word = 0u64;
            for (i, &v) in rem.iter().enumerate() {
                word |= (v as u64) << (i * 16);
            }
            h0 = (h0 ^ word ^ (rem.len() as u64)).wrapping_mul(0x0100_0000_01b3);
            h1 = (h1 ^ word.rotate_left(23)).wrapping_mul(0x94d0_49bb_1331_11eb);
        }
        ResidentWeightKey {
            ptr: w.as_ptr() as usize,
            cols,
            rows,
            len: w.len(),
            h0,
            h1,
        }
    }

    struct AnePlanHandle {
        raw: *mut DubuAneCompiledPlan,
        resident_w: Option<ResidentWeightKey>,
        resident_run_id: Option<u64>,
    }

    struct AnePlanSlot {
        handle: Mutex<AnePlanHandle>,
        surface_op: Mutex<()>,
    }

    // SAFETY: Each `AnePlanHandle` is exclusively accessed under its own `Mutex`.
    unsafe impl Send for AnePlanHandle {}

    impl Drop for AnePlanHandle {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                // SAFETY: `self.raw` was allocated by `dubu_ane_plan_create` and is destroyed once.
                unsafe { dubu_ane_plan_destroy(self.raw) };
                self.raw = core::ptr::null_mut();
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct PlanKey {
        m: usize,
        k: usize,
        n: usize,
        dual: bool,
    }

    struct PlanEntry {
        plan: Arc<AnePlanSlot>,
        surface_bytes: usize,
    }

    struct PlanCache {
        entries: HashMap<PlanKey, PlanEntry>,
        order: VecDeque<PlanKey>,
        used_bytes: usize,
    }

    impl PlanCache {
        fn new() -> Self {
            Self {
                entries: HashMap::new(),
                order: VecDeque::new(),
                used_bytes: 0,
            }
        }

        fn get(&mut self, key: PlanKey) -> Option<Arc<AnePlanSlot>> {
            let plan = self.entries.get(&key).map(|e| Arc::clone(&e.plan))?;
            if let Some(pos) = self.order.iter().position(|&k| k == key) {
                self.order.remove(pos);
                self.order.push_back(key);
            }
            Some(plan)
        }

        fn insert(&mut self, key: PlanKey, plan: Arc<AnePlanSlot>, surface_bytes: usize) {
            if let Some(prev) = self.entries.remove(&key) {
                self.used_bytes = self.used_bytes.saturating_sub(prev.surface_bytes);
                if let Some(pos) = self.order.iter().position(|&k| k == key) {
                    self.order.remove(pos);
                }
            }
            while self.entries.len() >= MAX_CACHED_PLANS
                || (self.used_bytes.saturating_add(surface_bytes) > MAX_CACHED_SURFACE_BYTES
                    && !self.entries.is_empty())
            {
                let Some(oldest) = self.order.pop_front() else {
                    break;
                };
                if let Some(removed) = self.entries.remove(&oldest) {
                    self.used_bytes = self.used_bytes.saturating_sub(removed.surface_bytes);
                }
            }
            self.used_bytes = self.used_bytes.saturating_add(surface_bytes);
            self.entries.insert(
                key,
                PlanEntry {
                    plan,
                    surface_bytes,
                },
            );
            self.order.push_back(key);
        }
    }

    fn estimate_surface_bytes(m: usize, k: usize, n: usize, dual: bool) -> usize {
        let x_bytes = m.saturating_mul(ane_aligned_stride(k, 2));
        let w_bytes = k.saturating_mul(ane_aligned_stride(n, 2));
        let y_bytes = m.saturating_mul(ane_aligned_stride(n, 2));
        if dual {
            x_bytes
                .saturating_add(w_bytes.saturating_mul(2))
                .saturating_add(y_bytes.saturating_mul(2))
        } else {
            x_bytes.saturating_add(w_bytes).saturating_add(y_bytes)
        }
    }

    fn parse_compute_units_env() -> i32 {
        match std::env::var("DUBU_APPLE_ANE_COMPUTE_UNITS")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("cpu_only") | Some("cpu") | Some("1") => 1,
            Some("all") | Some("2") => 2,
            _ => 0, // default: MLComputeUnitsCPUAndNeuralEngine
        }
    }

    fn err_buf_to_string(buf: &[core::ffi::c_char]) -> String {
        // SAFETY: `set_err` always NUL-terminates `buf` when non-empty.
        unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }

    /// In-process Apple Neural Engine (`CoreML` MILSpec v7 + 64B-aligned `IOSurface`) GEMM executor.
    pub struct AppleAneCoreMlExecutor {
        cache_dir: PathBuf,
        hw_fingerprint: String,
        compute_units_mode: i32,
        plans: Mutex<PlanCache>,
        scratch: Mutex<AneConversionScratch>,
    }

    impl AppleAneCoreMlExecutor {
        pub fn try_new(
            hw_fingerprint: impl Into<String>,
            cache_dir: Option<PathBuf>,
        ) -> Result<Self> {
            let cache_dir = cache_dir.unwrap_or_else(ArtifactCache::default_cache_dir);
            let compute_units_mode = parse_compute_units_env();
            Ok(Self {
                cache_dir,
                hw_fingerprint: hw_fingerprint.into(),
                compute_units_mode,
                plans: Mutex::new(PlanCache::new()),
                scratch: Mutex::new(AneConversionScratch::default()),
            })
        }

        /// Create a zero-copy `id<MTLTexture>` backed by a compiled plan's 64B-aligned `IOSurface`.
        ///
        /// # Safety
        /// `mtl_device_ptr` must be a valid non-null `id<MTLDevice>` Objective-C pointer.
        pub unsafe fn bind_surface_metal_texture(
            &self,
            m: usize,
            k: usize,
            n: usize,
            dual: bool,
            slot: AneSurfaceSlot,
            mtl_device_ptr: *mut core::ffi::c_void,
        ) -> Result<AneMetalSurfaceBinding> {
            if mtl_device_ptr.is_null() {
                return Err(NpuError::ExecutionFailed("null MTLDevice pointer".into()));
            }
            if !dual && matches!(slot, AneSurfaceSlot::W1 | AneSurfaceSlot::Y1) {
                return Err(NpuError::ShapeMismatch(format!(
                    "ANE surface slot {slot:?} requires a dual plan"
                )));
            }
            let plan = self.get_or_compile_plan(m, k, n, dual)?;
            let _op = plan
                .surface_op
                .lock()
                .map_err(|_| NpuError::ExecutionFailed("ANE surface mutex poisoned".into()))?;
            let guard = plan
                .handle
                .lock()
                .map_err(|_| NpuError::ExecutionFailed("ANE plan mutex poisoned".into()))?;
            // SAFETY: `guard.raw` is valid while locked; `mtl_device_ptr` satisfies caller contract.
            let raw_tex =
                unsafe { dubu_ane_surface_metal_texture(guard.raw, mtl_device_ptr, slot as i32) };
            // SAFETY: `dubu_ane_surface_metal_texture` returns a `+1` retained ObjC object or NULL.
            unsafe { AneMetalSurfaceBinding::from_raw(raw_tex, slot) }.ok_or_else(|| {
                NpuError::ExecutionFailed(format!(
                    "dubu_ane_surface_metal_texture returned null for slot {slot:?} [{m}x{k}x{n}]"
                ))
            })
        }

        fn get_or_compile_plan(
            &self,
            m: usize,
            k: usize,
            n: usize,
            dual: bool,
        ) -> Result<Arc<AnePlanSlot>> {
            let key = PlanKey { m, k, n, dual };
            if let Ok(mut guard) = self.plans.lock()
                && let Some(existing) = guard.get(key)
            {
                return Ok(existing);
            }

            let proto = if dual {
                build_coreml_fp16_dual_matmul_model(m, k, n)
            } else {
                build_coreml_fp16_matmul_model(m, k, n)
            };
            let kind_tag = if dual { "dual" } else { "single" };
            let cache_key = format!(
                "ane_{kind_tag}_{m}x{k}x{n}_{}",
                self.hw_fingerprint
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
                    .take(16)
                    .collect::<String>()
            );
            let c_dir = CString::new(self.cache_dir.to_string_lossy().as_bytes())
                .map_err(|e| NpuError::CacheError(format!("invalid cache dir: {e}")))?;
            let c_key = CString::new(cache_key)
                .map_err(|e| NpuError::CacheError(format!("invalid cache key: {e}")))?;
            let mut err_buf = [0 as core::ffi::c_char; 512];
            let mut cache_hit: i32 = 0;

            // SAFETY: pointers and lengths are valid for the duration of the FFI call.
            let raw = unsafe {
                dubu_ane_plan_create(
                    proto.as_ptr(),
                    proto.len(),
                    c_dir.as_ptr(),
                    c_key.as_ptr(),
                    m as i64,
                    k as i64,
                    n as i64,
                    i32::from(dual),
                    self.compute_units_mode,
                    &raw mut cache_hit,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if raw.is_null() {
                return Err(NpuError::CompileFailed(format!(
                    "CoreML ANE plan creation failed for {kind_tag} [{m}x{k}x{n}]: {}",
                    err_buf_to_string(&err_buf)
                )));
            }

            let plan = Arc::new(AnePlanSlot {
                handle: Mutex::new(AnePlanHandle {
                    raw,
                    resident_w: None,
                    resident_run_id: None,
                }),
                surface_op: Mutex::new(()),
            });
            let surface_bytes = estimate_surface_bytes(m, k, n, dual);
            if let Ok(mut guard) = self.plans.lock() {
                guard.insert(key, Arc::clone(&plan), surface_bytes);
            }
            Ok(plan)
        }

        /// Query `MLComputePlan` for the preferred compute device of the compiled MIL `matmul` op.
        pub fn preferred_compute_device(
            &self,
            m: usize,
            k: usize,
            n: usize,
            dual: bool,
        ) -> Result<String> {
            let plan = self.get_or_compile_plan(m, k, n, dual)?;
            let _op = plan
                .surface_op
                .lock()
                .map_err(|_| NpuError::ExecutionFailed("ANE surface mutex poisoned".into()))?;
            let guard = plan
                .handle
                .lock()
                .map_err(|_| NpuError::ExecutionFailed("ANE plan mutex poisoned".into()))?;
            let mut out_buf = [0 as core::ffi::c_char; 256];
            // SAFETY: `guard.raw` is a live plan and `out_buf` is valid writable memory.
            let rc = unsafe {
                dubu_ane_plan_preferred_device(guard.raw, out_buf.as_mut_ptr(), out_buf.len())
            };
            if rc != 0 {
                return Err(NpuError::ExecutionFailed(
                    "MLComputePlan device query failed".into(),
                ));
            }
            Ok(err_buf_to_string(&out_buf))
        }

        fn run_tile_f16(
            &self,
            x_f16: &[u16],
            w_kn_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
        ) -> Result<Vec<u16>> {
            let plan = self.get_or_compile_plan(batch, cols, rows, false)?;
            let _op = plan
                .surface_op
                .lock()
                .map_err(|_| NpuError::ExecutionFailed("ANE surface mutex poisoned".into()))?;
            let raw = {
                let mut h = plan
                    .handle
                    .lock()
                    .map_err(|_| NpuError::ExecutionFailed("ANE plan mutex poisoned".into()))?;
                h.resident_w = None;
                h.resident_run_id = None;
                h.raw
            };
            let mut out = vec![0u16; batch * rows];
            let mut err_buf = [0 as core::ffi::c_char; 512];
            // SAFETY: caller verified slice bounds; `_op` serializes IOSurface access.
            let rc = unsafe {
                dubu_ane_plan_run_f16(
                    raw,
                    x_f16.as_ptr(),
                    w_kn_f16.as_ptr(),
                    out.as_mut_ptr(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(NpuError::ExecutionFailed(format!(
                    "ANE gemm_f16 failed: {}",
                    err_buf_to_string(&err_buf)
                )));
            }
            Ok(out)
        }

        fn run_tile_f32_f16_into(
            &self,
            x_f32: &[f32],
            w_kn_f16: &[u16],
            out: &mut [f32],
            batch: usize,
            cols: usize,
            rows: usize,
        ) -> Result<()> {
            self.run_tile_f32_f16_into_inner(x_f32, w_kn_f16, out, batch, cols, rows, None)
        }

        #[allow(clippy::too_many_arguments)]
        fn run_tile_f32_f16_into_inner(
            &self,
            x_f32: &[f32],
            w_kn_f16: &[u16],
            out: &mut [f32],
            batch: usize,
            cols: usize,
            rows: usize,
            tile_run_id: Option<u64>,
        ) -> Result<()> {
            // Avoid hashing large single-shot weights across distinct layers on M=1-tile prefills;
            // multi-M-tile loops authenticate consecutive M-tiles via `tile_run_id` under `_op`.
            const MAX_AUTO_HASH_ELEMS: usize = 4 * 1024 * 1024;
            let plan = self.get_or_compile_plan(batch, cols, rows, false)?;
            let _op = plan
                .surface_op
                .lock()
                .map_err(|_| NpuError::ExecutionFailed("ANE surface mutex poisoned".into()))?;
            let (raw, run_hit, header_match, prev_key) = {
                let h = plan
                    .handle
                    .lock()
                    .map_err(|_| NpuError::ExecutionFailed("ANE plan mutex poisoned".into()))?;
                let rhit = tile_run_id.is_some() && h.resident_run_id == tile_run_id;
                let matched = !rhit
                    && h.resident_w.is_some_and(|k| {
                        resident_weight_key_matches_header(k, w_kn_f16, cols, rows)
                    });
                (h.raw, rhit, matched, h.resident_w)
            };
            let computed_key = if run_hit {
                None
            } else if tile_run_id.is_none()
                && (header_match || w_kn_f16.len() <= MAX_AUTO_HASH_ELEMS)
            {
                Some(resident_weight_key(w_kn_f16, cols, rows))
            } else {
                None
            };
            let resident =
                run_hit || (header_match && prev_key == computed_key && computed_key.is_some());
            let mut err_buf = [0 as core::ffi::c_char; 512];
            let t_ane = std::time::Instant::now();
            // SAFETY: caller verified slice bounds; `_op` serializes IOSurface access.
            let mut rc = unsafe {
                if resident {
                    dubu_ane_plan_run_f32_f16_resident_w(
                        raw,
                        x_f32.as_ptr(),
                        out.as_mut_ptr(),
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                } else {
                    dubu_ane_plan_run_f32_f16(
                        raw,
                        x_f32.as_ptr(),
                        w_kn_f16.as_ptr(),
                        out.as_mut_ptr(),
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                }
            };
            let mut used_resident = resident;
            if rc != 0 && resident {
                if let Ok(mut h) = plan.handle.lock() {
                    h.resident_w = None;
                    h.resident_run_id = None;
                }
                used_resident = false;
                // SAFETY: fall back once to full W0 upload after a resident-W error.
                rc = unsafe {
                    dubu_ane_plan_run_f32_f16(
                        raw,
                        x_f32.as_ptr(),
                        w_kn_f16.as_ptr(),
                        out.as_mut_ptr(),
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                };
            }
            if rc != 0 {
                if let Ok(mut h) = plan.handle.lock() {
                    h.resident_w = None;
                    h.resident_run_id = None;
                }
                return Err(NpuError::ExecutionFailed(format!(
                    "ANE gemm_f32_with_f16_weights failed: {}",
                    err_buf_to_string(&err_buf)
                )));
            }
            if !used_resident && let Ok(mut h) = plan.handle.lock() {
                h.resident_w = computed_key;
                h.resident_run_id = tile_run_id;
            }
            if crate::npu::backend::npu_profile_enabled() {
                let us = t_ane.elapsed().as_micros() as u64;
                let gf = (2.0 * (batch as f64) * (cols as f64) * (rows as f64))
                    / ((us.max(1) as f64) * 1.0e3);
                eprintln!(
                    "[dubu-npu-profile] apple_ane op=single [{batch}x{cols}x{rows}] resident_w={used_resident} exec={us}us tflops={:.2}",
                    gf / 1000.0
                );
            }
            Ok(())
        }

        fn run_tile_f32_f16(
            &self,
            x_f32: &[f32],
            w_kn_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
        ) -> Result<Vec<f32>> {
            let mut out = vec![0.0f32; batch * rows];
            self.run_tile_f32_f16_into(x_f32, w_kn_f16, &mut out, batch, cols, rows)?;
            Ok(out)
        }

        #[allow(clippy::too_many_arguments)]
        fn run_tile_dual_f32_f16_into(
            &self,
            x_f32: &[f32],
            w0_kn_f16: &[u16],
            w1_kn_f16: &[u16],
            y0: &mut [f32],
            y1: &mut [f32],
            batch: usize,
            cols: usize,
            rows: usize,
        ) -> Result<()> {
            let plan = self.get_or_compile_plan(batch, cols, rows, true)?;
            let _op = plan
                .surface_op
                .lock()
                .map_err(|_| NpuError::ExecutionFailed("ANE surface mutex poisoned".into()))?;
            let raw = {
                let h = plan
                    .handle
                    .lock()
                    .map_err(|_| NpuError::ExecutionFailed("ANE plan mutex poisoned".into()))?;
                h.raw
            };
            let mut err_buf = [0 as core::ffi::c_char; 512];
            // SAFETY: caller verified slice bounds; `_op` serializes IOSurface access.
            let rc = unsafe {
                dubu_ane_plan_run_dual_f32_f16(
                    raw,
                    x_f32.as_ptr(),
                    w0_kn_f16.as_ptr(),
                    w1_kn_f16.as_ptr(),
                    y0.as_mut_ptr(),
                    y1.as_mut_ptr(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(NpuError::ExecutionFailed(format!(
                    "ANE dual gemm failed: {}",
                    err_buf_to_string(&err_buf)
                )));
            }
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        fn run_tile_dual_f32_f16(
            &self,
            x_f32: &[f32],
            w0_kn_f16: &[u16],
            w1_kn_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
        ) -> Result<(Vec<f32>, Vec<f32>)> {
            let mut y0 = vec![0.0f32; batch * rows];
            let mut y1 = vec![0.0f32; batch * rows];
            self.run_tile_dual_f32_f16_into(
                x_f32, w0_kn_f16, w1_kn_f16, &mut y0, &mut y1, batch, cols, rows,
            )?;
            Ok((y0, y1))
        }

        #[allow(clippy::too_many_arguments)]
        fn exec_f32_with_f16_weights_tiled(
            &self,
            x_f32: &[f32],
            w_kn_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
            x_scratch: &mut Vec<f32>,
            w_scratch: &mut Vec<u16>,
            y_scratch: &mut Vec<f32>,
        ) -> Result<Vec<f32>> {
            let m_tiles = super::ane_tile_ranges(batch, super::ANE_MAX_M_TILE);
            let k_tiles = super::ane_tile_ranges(cols, super::ANE_MAX_SURFACE_DIM);
            let n_tiles = super::ane_tile_ranges(rows, super::ANE_MAX_SURFACE_DIM);
            let mut out = vec![0.0f32; batch * rows];
            // Iterate `k -> n -> m` so consecutive M-tiles of the same `(k_len, n_len)` plan
            // reuse the already-populated `w0` IOSurface with zero hashing.
            for &(k0, k_len) in &k_tiles {
                for &(n0, n_len) in &n_tiles {
                    let w_sub: &[u16] = if n0 == 0 && n_len == rows {
                        &w_kn_f16[k0 * rows..(k0 + k_len) * rows]
                    } else {
                        AneConversionScratch::copy_tile_into(
                            w_scratch, w_kn_f16, rows, k0, k_len, n0, n_len,
                        );
                        w_scratch.as_slice()
                    };
                    static NEXT_TILE_RUN_ID: core::sync::atomic::AtomicU64 =
                        core::sync::atomic::AtomicU64::new(1);
                    let run_id =
                        NEXT_TILE_RUN_ID.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                    for &(m0, m_len) in &m_tiles {
                        let x_sub: &[f32] = if k0 == 0 && k_len == cols {
                            &x_f32[m0 * cols..(m0 + m_len) * cols]
                        } else {
                            AneConversionScratch::copy_tile_into(
                                x_scratch, x_f32, cols, m0, m_len, k0, k_len,
                            );
                            x_scratch.as_slice()
                        };
                        AneConversionScratch::resize_zeroed(y_scratch, m_len * n_len);
                        self.run_tile_f32_f16_into_inner(
                            x_sub,
                            w_sub,
                            y_scratch,
                            m_len,
                            k_len,
                            n_len,
                            Some(run_id),
                        )?;
                        for r in 0..m_len {
                            let dst_off = (m0 + r) * rows + n0;
                            let src_off = r * n_len;
                            if k0 == 0 {
                                out[dst_off..dst_off + n_len]
                                    .copy_from_slice(&y_scratch[src_off..src_off + n_len]);
                            } else {
                                for c in 0..n_len {
                                    out[dst_off + c] += y_scratch[src_off + c];
                                }
                            }
                        }
                    }
                }
            }
            Ok(out)
        }
    }

    fn extract_tile<T: Copy>(
        src: &[T],
        src_cols: usize,
        r0: usize,
        r_len: usize,
        c0: usize,
        c_len: usize,
    ) -> Vec<T> {
        let mut out = Vec::with_capacity(r_len * c_len);
        for r in r0..r0 + r_len {
            let base = r * src_cols + c0;
            out.extend_from_slice(&src[base..base + c_len]);
        }
        out
    }

    impl GemmExecutor for AppleAneCoreMlExecutor {
        fn name(&self) -> &'static str {
            "apple-ane-coreml"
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
            if batch == 0 || cols == 0 || rows == 0 {
                return Ok(Vec::new());
            }
            if x_f16.len() < batch * cols || w_kn_f16.len() < cols * rows {
                return Err(NpuError::ShapeMismatch(format!(
                    "ANE gemm_f16 buffer too small for [{batch}x{cols}] * [{cols}x{rows}]"
                )));
            }
            if batch <= super::ANE_MAX_M_TILE
                && cols <= super::ANE_MAX_SURFACE_DIM
                && rows <= super::ANE_MAX_SURFACE_DIM
            {
                return self.run_tile_f16(x_f16, w_kn_f16, batch, cols, rows);
            }
            let m_tiles = super::ane_tile_ranges(batch, super::ANE_MAX_M_TILE);
            let k_tiles = super::ane_tile_ranges(cols, super::ANE_MAX_SURFACE_DIM);
            let n_tiles = super::ane_tile_ranges(rows, super::ANE_MAX_SURFACE_DIM);
            if k_tiles.len() == 1 {
                let mut out = vec![0u16; batch * rows];
                for &(m0, m_len) in &m_tiles {
                    let x_sub = &x_f16[m0 * cols..(m0 + m_len) * cols];
                    for &(n0, n_len) in &n_tiles {
                        let w_sub = extract_tile(w_kn_f16, rows, 0, cols, n0, n_len);
                        let y_sub = self.run_tile_f16(x_sub, &w_sub, m_len, cols, n_len)?;
                        for r in 0..m_len {
                            let dst_off = (m0 + r) * rows + n0;
                            out[dst_off..dst_off + n_len]
                                .copy_from_slice(&y_sub[r * n_len..(r + 1) * n_len]);
                        }
                    }
                }
                return Ok(out);
            }
            let mut acc = vec![0.0f32; batch * rows];
            for &(m0, m_len) in &m_tiles {
                for &(k0, k_len) in &k_tiles {
                    let x_sub = extract_tile(x_f16, cols, m0, m_len, k0, k_len);
                    for &(n0, n_len) in &n_tiles {
                        let w_sub = extract_tile(w_kn_f16, rows, k0, k_len, n0, n_len);
                        let y_sub = self.run_tile_f16(&x_sub, &w_sub, m_len, k_len, n_len)?;
                        for r in 0..m_len {
                            let dst_off = (m0 + r) * rows + n0;
                            let src_off = r * n_len;
                            for c in 0..n_len {
                                acc[dst_off + c] += f16::from_bits(y_sub[src_off + c]).to_f32();
                            }
                        }
                    }
                }
            }
            Ok(acc
                .into_iter()
                .map(|v| f16::from_f32(v).to_bits())
                .collect())
        }

        fn gemm_f32_with_f16_weights(
            &self,
            x_f32: &[f32],
            w_kn_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
        ) -> Result<Vec<f32>> {
            if batch == 0 || cols == 0 || rows == 0 {
                return Ok(Vec::new());
            }
            if x_f32.len() < batch * cols || w_kn_f16.len() < cols * rows {
                return Err(NpuError::ShapeMismatch(format!(
                    "ANE gemm_f32_with_f16_weights buffer too small for [{batch}x{cols}] * [{cols}x{rows}]"
                )));
            }
            if batch <= super::ANE_MAX_M_TILE
                && cols <= super::ANE_MAX_SURFACE_DIM
                && rows <= super::ANE_MAX_SURFACE_DIM
            {
                return self.run_tile_f32_f16(x_f32, w_kn_f16, batch, cols, rows);
            }
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| NpuError::ExecutionFailed("ANE scratch mutex poisoned".into()))?;
            let s = &mut *scratch;
            self.exec_f32_with_f16_weights_tiled(
                x_f32,
                w_kn_f16,
                batch,
                cols,
                rows,
                &mut s.x_f32,
                &mut s.w0_f16,
                &mut s.y0_f32,
            )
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
            if batch == 0 || cols == 0 || rows == 0 {
                return Ok((Vec::new(), Vec::new()));
            }
            if x_f32.len() < batch * cols
                || w0_kn_f16.len() < cols * rows
                || w1_kn_f16.len() < cols * rows
            {
                return Err(NpuError::ShapeMismatch(format!(
                    "ANE dual gemm buffer too small for [{batch}x{cols}] * 2x[{cols}x{rows}]"
                )));
            }
            if batch <= super::ANE_MAX_M_TILE
                && cols <= super::ANE_MAX_SURFACE_DIM
                && rows <= super::ANE_MAX_SURFACE_DIM
            {
                return self.run_tile_dual_f32_f16(x_f32, w0_kn_f16, w1_kn_f16, batch, cols, rows);
            }
            let m_tiles = super::ane_tile_ranges(batch, super::ANE_MAX_M_TILE);
            let k_tiles = super::ane_tile_ranges(cols, super::ANE_MAX_SURFACE_DIM);
            let n_tiles = super::ane_tile_ranges(rows, super::ANE_MAX_SURFACE_DIM);
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| NpuError::ExecutionFailed("ANE scratch mutex poisoned".into()))?;
            let s = &mut *scratch;
            let mut y0 = vec![0.0f32; batch * rows];
            let mut y1 = vec![0.0f32; batch * rows];
            for &(m0, m_len) in &m_tiles {
                for &(k0, k_len) in &k_tiles {
                    let x_sub: &[f32] = if k0 == 0 && k_len == cols {
                        &x_f32[m0 * cols..(m0 + m_len) * cols]
                    } else {
                        AneConversionScratch::copy_tile_into(
                            &mut s.x_f32,
                            x_f32,
                            cols,
                            m0,
                            m_len,
                            k0,
                            k_len,
                        );
                        s.x_f32.as_slice()
                    };
                    for &(n0, n_len) in &n_tiles {
                        let (w0_sub, w1_sub): (&[u16], &[u16]) = if n0 == 0 && n_len == rows {
                            (
                                &w0_kn_f16[k0 * rows..(k0 + k_len) * rows],
                                &w1_kn_f16[k0 * rows..(k0 + k_len) * rows],
                            )
                        } else {
                            AneConversionScratch::copy_tile_into(
                                &mut s.w0_f16,
                                w0_kn_f16,
                                rows,
                                k0,
                                k_len,
                                n0,
                                n_len,
                            );
                            AneConversionScratch::copy_tile_into(
                                &mut s.w1_f16,
                                w1_kn_f16,
                                rows,
                                k0,
                                k_len,
                                n0,
                                n_len,
                            );
                            (s.w0_f16.as_slice(), s.w1_f16.as_slice())
                        };
                        AneConversionScratch::resize_zeroed(&mut s.y0_f32, m_len * n_len);
                        AneConversionScratch::resize_zeroed(&mut s.y1_f32, m_len * n_len);
                        self.run_tile_dual_f32_f16_into(
                            x_sub,
                            w0_sub,
                            w1_sub,
                            &mut s.y0_f32,
                            &mut s.y1_f32,
                            m_len,
                            k_len,
                            n_len,
                        )?;
                        for r in 0..m_len {
                            let dst_off = (m0 + r) * rows + n0;
                            let src_off = r * n_len;
                            if k0 == 0 {
                                y0[dst_off..dst_off + n_len]
                                    .copy_from_slice(&s.y0_f32[src_off..src_off + n_len]);
                                y1[dst_off..dst_off + n_len]
                                    .copy_from_slice(&s.y1_f32[src_off..src_off + n_len]);
                            } else {
                                for c in 0..n_len {
                                    y0[dst_off + c] += s.y0_f32[src_off + c];
                                    y1[dst_off + c] += s.y1_f32[src_off + c];
                                }
                            }
                        }
                    }
                }
            }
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
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| NpuError::ExecutionFailed("ANE scratch mutex poisoned".into()))?;
            let s = &mut *scratch;
            AneConversionScratch::resize_zeroed(&mut s.dequant_w_f16, cols * rows);
            s.dequant_w_f16
                .par_chunks_mut(rows)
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
                        let d = f16::from_bits(s_bits).to_f32();
                        let q_word = qs_u32[r * qs_row_stride_u32 + word_idx];
                        let q = ((q_word >> byte_shift) as u8) as i8;
                        *dst = f16::from_f32(d * (q as f32)).to_bits();
                    }
                });
            if batch == 0 || cols == 0 || rows == 0 {
                return Ok(Vec::new());
            }
            if x_f32.len() < batch * cols {
                return Err(NpuError::ShapeMismatch(format!(
                    "ANE gemm_q8_0_soa buffer too small for [{batch}x{cols}] * [{cols}x{rows}]"
                )));
            }
            if batch <= super::ANE_MAX_M_TILE
                && cols <= super::ANE_MAX_SURFACE_DIM
                && rows <= super::ANE_MAX_SURFACE_DIM
            {
                return self.run_tile_f32_f16(x_f32, &s.dequant_w_f16, batch, cols, rows);
            }
            self.exec_f32_with_f16_weights_tiled(
                x_f32,
                &s.dequant_w_f16,
                batch,
                cols,
                rows,
                &mut s.x_f32,
                &mut s.w0_f16,
                &mut s.y0_f32,
            )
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
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| NpuError::ExecutionFailed("ANE scratch mutex poisoned".into()))?;
            let s = &mut *scratch;
            AneConversionScratch::resize_zeroed(&mut s.dequant_w_f16, cols * rows);
            s.dequant_w_f16
                .par_chunks_mut(rows)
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
                        let d = f16::from_bits(s_bits).to_f32();
                        let byte = ((qs_u32[r * blocks_per_row * 4 + word_idx] >> byte_shift)
                            & 0xFF) as u8;
                        let nib = if hi_nibble { byte >> 4 } else { byte & 0x0F };
                        *dst = f16::from_f32(d * ((nib as i32 - 8) as f32)).to_bits();
                    }
                });
            if batch == 0 || cols == 0 || rows == 0 {
                return Ok(Vec::new());
            }
            if x_f32.len() < batch * cols {
                return Err(NpuError::ShapeMismatch(format!(
                    "ANE gemm_q4_0_soa buffer too small for [{batch}x{cols}] * [{cols}x{rows}]"
                )));
            }
            if batch <= super::ANE_MAX_M_TILE
                && cols <= super::ANE_MAX_SURFACE_DIM
                && rows <= super::ANE_MAX_SURFACE_DIM
            {
                return self.run_tile_f32_f16(x_f32, &s.dequant_w_f16, batch, cols, rows);
            }
            self.exec_f32_with_f16_weights_tiled(
                x_f32,
                &s.dequant_w_f16,
                batch,
                cols,
                rows,
                &mut s.x_f32,
                &mut s.w0_f16,
                &mut s.y0_f32,
            )
        }
    }
}

/// Square matrix dimension for the Metal 4 MPP startup GEMM attestation canary.
pub const METAL_MPP_CANARY_MATRIX: usize = 1024;

/// Deterministic `1024x1024` Metal 4 MPP startup canary configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetalMppCanaryConfig {
    /// Square matrix dimension (`1024` by default).
    pub matrix_size: usize,
    /// Maximum permitted absolute error against the deterministic CPU reference.
    pub max_abs_tol: f32,
    /// Deterministic input seed.
    pub seed: u64,
}

impl Default for MetalMppCanaryConfig {
    fn default() -> Self {
        Self {
            matrix_size: METAL_MPP_CANARY_MATRIX,
            max_abs_tol: 1.0e-2,
            seed: 0x4d45_5441_4c34_4d50,
        }
    }
}

/// Structured canary status (`Pass` or explicit `FallbackWarn`, never silent).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalMppCanaryStatus {
    /// Metal 4 MPP output matched the reference within tolerance.
    Pass,
    /// Metal 4 MPP is unavailable/unsupported or failed attestation; caller must fall back
    /// explicitly to the standard Metal path and emit telemetry.
    FallbackWarn,
}

/// Failure class that forced a [`MetalMppCanaryStatus::FallbackWarn`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalMppCanaryIssue {
    /// Output was finite but exceeded `max_abs_tol`.
    NumericalMismatch,
    /// Output or reference contained NaN/Inf.
    NonFinite,
    /// OS/architecture cannot host Metal 4 MPP (requires macOS aarch64).
    UnsupportedPlatform,
    /// Supported platform, but the Metal 4 MPP runtime bridge/path is unavailable.
    BackendUnavailable,
    /// Output length did not match `matrix_size * matrix_size`.
    ShapeMismatch,
    /// Runner returned an execution error.
    BackendError,
}

impl MetalMppCanaryIssue {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NumericalMismatch => "NumericalMismatch",
            Self::NonFinite => "NonFinite",
            Self::UnsupportedPlatform => "UnsupportedPlatform",
            Self::BackendUnavailable => "BackendUnavailable",
            Self::ShapeMismatch => "ShapeMismatch",
            Self::BackendError => "BackendError",
        }
    }
}

/// Result of the Metal 4 MPP startup attestation canary.
#[derive(Debug, Clone, PartialEq)]
pub struct MetalMppCanaryResult {
    pub status: MetalMppCanaryStatus,
    pub issue: Option<MetalMppCanaryIssue>,
    pub matrix_size: usize,
    pub max_abs_err: f32,
    pub reason: String,
    /// Structured explicit warning text whenever `status == FallbackWarn`.
    pub warning: Option<String>,
}

impl MetalMppCanaryResult {
    #[inline]
    pub fn is_pass(&self) -> bool {
        self.status == MetalMppCanaryStatus::Pass
    }

    /// Emit the mandatory telemetry warning for any fallback result.
    pub fn emit_warning(&self) {
        if let Some(warning) = &self.warning {
            eprintln!("[dubu-npu][WARN] {warning}");
        }
    }
}

fn canary_fallback_result(
    config: &MetalMppCanaryConfig,
    issue: MetalMppCanaryIssue,
    max_abs_err: f32,
    detail: impl AsRef<str>,
) -> MetalMppCanaryResult {
    let status = MetalMppCanaryStatus::FallbackWarn;
    let reason = format!("{}: {}", issue.as_str(), detail.as_ref());
    let warning = format!(
        "metal4-mpp-canary status={} issue={} matrix={}x{} max_abs_err={:.6e} tol={:.6e} reason={} action=fallback_to_standard_metal_path",
        status.as_str(),
        issue.as_str(),
        config.matrix_size,
        config.matrix_size,
        max_abs_err,
        config.max_abs_tol,
        reason
    );
    let result = MetalMppCanaryResult {
        status,
        issue: Some(issue),
        matrix_size: config.matrix_size,
        max_abs_err,
        reason,
        warning: Some(warning),
    };
    result.emit_warning();
    result
}

impl MetalMppCanaryStatus {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "Pass",
            Self::FallbackWarn => "FallbackWarn",
        }
    }
}

/// Validate a Metal 4 MPP canary output against a deterministic reference output.
///
/// Rejects NaN/Inf, shape mismatches, and errors beyond `config.max_abs_tol`. Every failure
/// produces [`MetalMppCanaryStatus::FallbackWarn`] with an explicit warning emitted via
/// `eprintln!` and stored in [`MetalMppCanaryResult::warning`].
pub fn verify_metal4_mpp_canary_output(
    config: &MetalMppCanaryConfig,
    expected: &[f32],
    actual: &[f32],
) -> MetalMppCanaryResult {
    let n = config.matrix_size;
    let expected_len = n.saturating_mul(n);
    if n == 0 || expected.len() != expected_len || actual.len() != expected_len {
        return canary_fallback_result(
            config,
            MetalMppCanaryIssue::ShapeMismatch,
            0.0,
            format!(
                "expected {expected_len} elements for {n}x{n}, got expected={} actual={}",
                expected.len(),
                actual.len()
            ),
        );
    }
    let mut max_abs_err = 0.0f32;
    for (idx, (&ref_val, &out_val)) in expected.iter().zip(actual.iter()).enumerate() {
        if !ref_val.is_finite() || !out_val.is_finite() {
            return canary_fallback_result(
                config,
                MetalMppCanaryIssue::NonFinite,
                f32::INFINITY,
                format!("non-finite value at element {idx}: reference={ref_val} actual={out_val}"),
            );
        }
        let err = (out_val - ref_val).abs();
        if !err.is_finite() {
            return canary_fallback_result(
                config,
                MetalMppCanaryIssue::NonFinite,
                f32::INFINITY,
                format!("non-finite absolute error at element {idx}"),
            );
        }
        max_abs_err = max_abs_err.max(err);
    }
    if !config.max_abs_tol.is_finite() || config.max_abs_tol < 0.0 {
        return canary_fallback_result(
            config,
            MetalMppCanaryIssue::NumericalMismatch,
            max_abs_err,
            format!(
                "invalid non-finite or negative tolerance {:.6e}",
                config.max_abs_tol
            ),
        );
    }
    if !max_abs_err.is_finite() || max_abs_err > config.max_abs_tol {
        return canary_fallback_result(
            config,
            MetalMppCanaryIssue::NumericalMismatch,
            max_abs_err,
            format!(
                "max_abs_err {max_abs_err:.6e} exceeds tolerance {:.6e}",
                config.max_abs_tol
            ),
        );
    }
    MetalMppCanaryResult {
        status: MetalMppCanaryStatus::Pass,
        issue: None,
        matrix_size: n,
        max_abs_err,
        reason: format!(
            "Pass: max_abs_err {max_abs_err:.6e} <= tol {:.6e} for {n}x{n}",
            config.max_abs_tol
        ),
        warning: None,
    }
}

/// Deterministic small-integer synthetic inputs for the Metal 4 MPP startup canary.
pub fn metal_mpp_canary_synthetic_inputs(config: &MetalMppCanaryConfig) -> (Vec<f32>, Vec<f32>) {
    let n = config.matrix_size;
    let len = n.saturating_mul(n);
    let synth = |idx: usize, salt: u64| -> f32 {
        let mut x =
            (idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ config.seed.wrapping_add(salt);
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        ((x % 7) as i32 - 3) as f32
    };
    let a = (0..len).map(|i| synth(i, 0x1111_2222_3333_4444)).collect();
    let b = (0..len).map(|i| synth(i, 0xaaaa_bbbb_cccc_dddd)).collect();
    (a, b)
}

/// Deterministic row-major CPU reference GEMM `C = A * B` (`n x n`).
pub fn reference_metal_mpp_gemm(a: &[f32], b: &[f32], n: usize) -> Vec<f32> {
    let len = n.saturating_mul(n);
    let mut out = vec![0.0f32; len];
    if a.len() < len || b.len() < len {
        return out;
    }
    for row in 0..n {
        let a_row = &a[row * n..(row + 1) * n];
        let out_row = &mut out[row * n..(row + 1) * n];
        for (k, &aik) in a_row.iter().enumerate() {
            let b_row = &b[k * n..(k + 1) * n];
            for (dst, &bkj) in out_row.iter_mut().zip(b_row.iter()) {
                *dst += aik * bkj;
            }
        }
    }
    out
}

/// Run the startup canary for an explicit platform-support flag.
///
/// When the platform is unsupported or no Metal 4 MPP runtime runner is linked, this returns
/// [`MetalMppCanaryStatus::FallbackWarn`] and always emits an explicit telemetry warning.
pub fn run_metal4_mpp_startup_canary_for_platform(
    config: &MetalMppCanaryConfig,
    platform_supported: bool,
) -> MetalMppCanaryResult {
    if !platform_supported {
        return canary_fallback_result(
            config,
            MetalMppCanaryIssue::UnsupportedPlatform,
            0.0,
            format!(
                "Metal 4 MPP requires macOS aarch64; current platform os={} arch={}",
                std::env::consts::OS,
                std::env::consts::ARCH
            ),
        );
    }
    canary_fallback_result(
        config,
        MetalMppCanaryIssue::BackendUnavailable,
        0.0,
        "Metal 4 MPP runtime bridge is unavailable in this build; standard Metal cmma8 path retained",
    )
}

/// Run the Metal 4 MPP startup attestation canary scaffold on the current host.
///
/// Unsupported platforms and builds without a linked native Metal 4 MPP runtime bridge return
/// `FallbackWarn` with an explicit warning (never silent fallback).
pub fn run_metal4_mpp_startup_canary(config: &MetalMppCanaryConfig) -> MetalMppCanaryResult {
    let platform_supported = cfg!(all(target_os = "macos", target_arch = "aarch64"));
    run_metal4_mpp_startup_canary_for_platform(config, platform_supported)
}

/// Execute the `1024x1024` synthetic GEMM canary through `runner` and validate its output.
///
/// `runner` receives `(a, b, matrix_size)` and must return the row-major MPP GEMM output.
/// Unsupported platforms or runner errors produce explicit `FallbackWarn` results.
pub fn run_metal4_mpp_canary_with_runner<F>(
    config: &MetalMppCanaryConfig,
    platform_supported: bool,
    runner: F,
) -> MetalMppCanaryResult
where
    F: FnOnce(&[f32], &[f32], usize) -> Result<Vec<f32>, String>,
{
    if !platform_supported {
        return canary_fallback_result(
            config,
            MetalMppCanaryIssue::UnsupportedPlatform,
            0.0,
            format!(
                "Metal 4 MPP requires macOS aarch64; current platform os={} arch={}",
                std::env::consts::OS,
                std::env::consts::ARCH
            ),
        );
    }
    if config.matrix_size == 0 {
        return canary_fallback_result(
            config,
            MetalMppCanaryIssue::ShapeMismatch,
            0.0,
            "matrix_size must be greater than zero",
        );
    }
    let (a, b) = metal_mpp_canary_synthetic_inputs(config);
    let expected = reference_metal_mpp_gemm(&a, &b, config.matrix_size);
    match runner(&a, &b, config.matrix_size) {
        Ok(actual) => verify_metal4_mpp_canary_output(config, &expected, &actual),
        Err(detail) => canary_fallback_result(
            config,
            MetalMppCanaryIssue::BackendError,
            0.0,
            format!("Metal 4 MPP runner error: {detail}"),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iosurface_stride_and_buckets() {
        assert_eq!(ane_aligned_stride(1, 2), 64);
        assert_eq!(ane_aligned_stride(32, 2), 64);
        assert_eq!(ane_aligned_stride(33, 2), 128);
        assert_eq!(ane_aligned_stride(2048, 2), 4096);
        assert_eq!(select_ane_bucket(1), Some(1));
        assert_eq!(select_ane_bucket(40), Some(64));
        assert_eq!(select_ane_bucket(128), Some(128));
        assert_eq!(select_ane_bucket(256), None);
    }

    #[test]
    fn coreml_mil_fp16_matmul_proto_is_deterministic_and_well_formed() {
        let m1 = build_coreml_fp16_matmul_model(64, 128, 256);
        let m2 = build_coreml_fp16_matmul_model(64, 128, 256);
        assert_eq!(m1, m2);
        // specificationVersion = 7 (field 1 varint = 0x08 0x07)
        assert_eq!(&m1[0..2], &[0x08, 0x07]);
        assert!(m1.windows(b"matmul".len()).any(|w| w == b"matmul"));
        assert!(m1.windows(b"CoreML6".len()).any(|w| w == b"CoreML6"));

        let dual = build_coreml_fp16_dual_matmul_model(64, 128, 256);
        assert!(dual.len() > m1.len());
        assert_eq!(&dual[0..2], &[0x08, 0x07]);
        assert!(dual.windows(b"W1".len()).any(|w| w == b"W1"));
        assert!(dual.windows(b"Y1".len()).any(|w| w == b"Y1"));
    }

    #[test]
    fn tile_ranges_balances_large_llm_dims() {
        assert_eq!(ane_tile_ranges(4096, ANE_MAX_SURFACE_DIM), vec![(0, 4096)]);
        assert_eq!(
            ane_tile_ranges(21504, ANE_MAX_SURFACE_DIM),
            vec![(0, 10752), (10752, 10752)]
        );
        assert_eq!(
            ane_tile_ranges(17000, ANE_MAX_SURFACE_DIM),
            vec![(0, 8500), (8500, 8500)]
        );
        assert_eq!(
            ane_tile_ranges(17001, ANE_MAX_SURFACE_DIM),
            vec![(0, 8501), (8501, 8500)]
        );
        // Long prompts (e.g. M=490) must split into balanced <= ANE_MAX_M_TILE (256) chunks.
        let m490 = ane_tile_ranges(490, ANE_MAX_M_TILE);
        assert_eq!(m490, vec![(0, 245), (245, 245)]);
        assert!(m490.iter().all(|&(_, len)| len <= ANE_MAX_M_TILE));
    }

    #[test]
    fn surface_slot_ffi_layout_and_scratch_reuse() {
        assert_eq!(
            core::mem::size_of::<AneSurfaceSlot>(),
            core::mem::size_of::<i32>()
        );
        assert_eq!(AneSurfaceSlot::X as i32, 0);
        assert_eq!(AneSurfaceSlot::W0 as i32, 1);
        assert_eq!(AneSurfaceSlot::Y0 as i32, 2);
        assert_eq!(AneSurfaceSlot::W1 as i32, 3);
        assert_eq!(AneSurfaceSlot::Y1 as i32, 4);

        let src_u16: Vec<u16> = (0..24).collect();
        let mut scratch = AneConversionScratch::default();
        AneConversionScratch::copy_tile_into(&mut scratch.w0_f16, &src_u16, 6, 1, 2, 2, 3);
        assert_eq!(scratch.w0_f16, vec![8, 9, 10, 14, 15, 16]);
        let ptr_u16 = scratch.w0_f16.as_ptr();
        let cap_u16 = scratch.w0_f16.capacity();

        // Smaller/equal tile reuses the existing allocation without reallocating.
        AneConversionScratch::copy_tile_into(&mut scratch.w0_f16, &src_u16, 6, 0, 2, 1, 2);
        assert_eq!(scratch.w0_f16, vec![1, 2, 7, 8]);
        assert_eq!(scratch.w0_f16.as_ptr(), ptr_u16);
        assert_eq!(scratch.w0_f16.capacity(), cap_u16);

        AneConversionScratch::resize_zeroed(&mut scratch.dequant_w_f16, 128);
        let deq_ptr = scratch.dequant_w_f16.as_ptr();
        let deq_cap = scratch.dequant_w_f16.capacity();
        assert!(scratch.dequant_w_f16.iter().all(|&v| v == 0));
        AneConversionScratch::resize_zeroed(&mut scratch.dequant_w_f16, 64);
        assert_eq!(scratch.dequant_w_f16.len(), 64);
        assert_eq!(scratch.dequant_w_f16.as_ptr(), deq_ptr);
        assert_eq!(scratch.dequant_w_f16.capacity(), deq_cap);

        AneConversionScratch::resize_zeroed(&mut scratch.y0_f32, 32);
        let y0_ptr = scratch.y0_f32.as_ptr();
        AneConversionScratch::resize_zeroed(&mut scratch.y0_f32, 16);
        assert_eq!(scratch.y0_f32.as_ptr(), y0_ptr);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn live_apple_ane_coreml_matmul_and_dual_parity() {
        use super::macos_coreml::AppleAneCoreMlExecutor;
        use crate::npu::backend::GemmExecutor;
        use half::f16;

        let tmp = tempfile::tempdir().unwrap();
        let exec = AppleAneCoreMlExecutor::try_new("test-ane", Some(tmp.path().to_path_buf()))
            .expect("init AppleAneCoreMlExecutor");

        // Test 32-aligned (64x256x192), non-32-aligned (17x50x37), and ANE-dispatched LLM shape
        // (64x1024x1024) + N>16384 and K>16384 tiled shapes.
        for &(m, k, n) in &[(64usize, 256usize, 192usize), (17, 50, 37)] {
            let x_f32: Vec<f32> = (0..m * k)
                .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.025)
                .collect();
            let w0_f16: Vec<u16> = (0..k * n)
                .map(|i| f16::from_f32((((i * 13 + 5) % 31) as f32 - 15.0) * 0.02).to_bits())
                .collect();
            let w1_f16: Vec<u16> = (0..k * n)
                .map(|i| f16::from_f32((((i * 19 + 7) % 27) as f32 - 13.0) * 0.02).to_bits())
                .collect();
            let x_f16: Vec<u16> = x_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();

            let mut ref0 = vec![0.0f64; m * n];
            let mut ref1 = vec![0.0f64; m * n];
            for row in 0..m {
                for col in 0..n {
                    let mut s0 = 0.0f64;
                    let mut s1 = 0.0f64;
                    for kk in 0..k {
                        let xv = f16::from_bits(x_f16[row * k + kk]).to_f32() as f64;
                        s0 += xv * (f16::from_bits(w0_f16[kk * n + col]).to_f32() as f64);
                        s1 += xv * (f16::from_bits(w1_f16[kk * n + col]).to_f32() as f64);
                    }
                    ref0[row * n + col] = s0;
                    ref1[row * n + col] = s1;
                }
            }

            let y_f16 = exec
                .gemm_f16(&x_f16, &w0_f16, m, k, n)
                .expect("ANE gemm_f16");
            let err_f16 = y_f16
                .iter()
                .zip(ref0.iter())
                .map(|(&g, &r)| (f16::from_bits(g).to_f32() as f64 - r).abs())
                .fold(0.0f64, f64::max);
            assert!(
                err_f16 < 1e-2,
                "ANE gemm_f16 [{m}x{k}x{n}] max_abs_err={err_f16:.6} >= 1e-2"
            );

            let y_f32 = exec
                .gemm_f32_with_f16_weights(&x_f32, &w0_f16, m, k, n)
                .expect("ANE gemm_f32_with_f16_weights");
            let err_f32 = y_f32
                .iter()
                .zip(ref0.iter())
                .map(|(&g, &r)| (g as f64 - r).abs())
                .fold(0.0f64, f64::max);
            assert!(
                err_f32 < 1e-2,
                "ANE gemm_f32_with_f16_weights [{m}x{k}x{n}] max_abs_err={err_f32:.6} >= 1e-2"
            );

            let (dy0, dy1) = exec
                .gemm_dual_f32_with_f16_weights(&x_f32, &w0_f16, &w1_f16, m, k, n)
                .expect("ANE gemm_dual_f32_with_f16_weights");
            let err_d0 = dy0
                .iter()
                .zip(ref0.iter())
                .map(|(&g, &r)| (g as f64 - r).abs())
                .fold(0.0f64, f64::max);
            let err_d1 = dy1
                .iter()
                .zip(ref1.iter())
                .map(|(&g, &r)| (g as f64 - r).abs())
                .fold(0.0f64, f64::max);
            assert!(
                err_d0 < 1e-2 && err_d1 < 1e-2,
                "ANE dual [{m}x{k}x{n}] err_d0={err_d0:.6} err_d1={err_d1:.6}"
            );
        }

        // Verify real LLM projection shape dispatches to MLNeuralEngineComputeDevice via MLComputePlan.
        {
            let (m, k, n) = (128usize, 2560usize, 1024usize);
            let x_f32: Vec<f32> = (0..m * k)
                .map(|i| (((i * 11 + 5) % 23) as f32 - 11.0) * 0.01)
                .collect();
            let w_f16: Vec<u16> = (0..k * n)
                .map(|i| f16::from_f32((((i * 7 + 3) % 19) as f32 - 9.0) * 0.01).to_bits())
                .collect();
            let y_f32 = exec
                .gemm_f32_with_f16_weights(&x_f32, &w_f16, m, k, n)
                .expect("ANE LLM shape gemm");
            // Spot-check 32 rows x 16 cols vs CPU f64 reference.
            let mut max_err = 0.0f64;
            for r in (0..m).step_by(4) {
                for c in (0..n).step_by(64) {
                    let mut acc = 0.0f64;
                    for kk in 0..k {
                        let xv = f16::from_f32(x_f32[r * k + kk]).to_f32() as f64;
                        let wv = f16::from_bits(w_f16[kk * n + c]).to_f32() as f64;
                        acc += xv * wv;
                    }
                    max_err = max_err.max((y_f32[r * n + c] as f64 - acc).abs());
                }
            }
            assert!(max_err < 1e-2, "ANE [{m}x{k}x{n}] max_err={max_err:.6}");
            let dev_desc = exec
                .preferred_compute_device(m, k, n, false)
                .expect("preferred_compute_device");
            println!(
                "[apple-ane-parity] shape=[{m}x{k}x{n}] preferred_device={dev_desc} max_err={max_err:.6}"
            );
            #[cfg(target_arch = "aarch64")]
            assert!(
                dev_desc.contains("MLNeuralEngineComputeDevice"),
                "expected MLNeuralEngineComputeDevice for [{m}x{k}x{n}], got {dev_desc}"
            );
        }

        // Verify N > 16384 and K > 16384 balanced IOSurface tiling parity (e.g. Gemma-4-31B 21504).
        for &(m, k, n) in &[(16usize, 64usize, 17000usize), (16, 17000, 64)] {
            let x_f32: Vec<f32> = (0..m * k)
                .map(|i| (((i * 13 + 7) % 17) as f32 - 8.0) * 0.005)
                .collect();
            let w_f16: Vec<u16> = (0..k * n)
                .map(|i| f16::from_f32((((i * 5 + 1) % 15) as f32 - 7.0) * 0.005).to_bits())
                .collect();
            let y_f32 = exec
                .gemm_f32_with_f16_weights(&x_f32, &w_f16, m, k, n)
                .expect("ANE tiled >16384 gemm");
            let mut max_err = 0.0f64;
            for r in 0..m {
                for c in (0..n).step_by((n / 32).max(1)) {
                    let mut acc = 0.0f64;
                    for kk in 0..k {
                        let xv = f16::from_f32(x_f32[r * k + kk]).to_f32() as f64;
                        let wv = f16::from_bits(w_f16[kk * n + c]).to_f32() as f64;
                        acc += xv * wv;
                    }
                    max_err = max_err.max((y_f32[r * n + c] as f64 - acc).abs());
                }
            }
            println!("[apple-ane-tiled] shape=[{m}x{k}x{n}] max_err={max_err:.6}");
            assert!(
                max_err < 1e-2,
                "ANE tiled [{m}x{k}x{n}] max_err={max_err:.6} >= 1e-2"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn live_apple_ane_concurrent_gpu_npu_branch_split() {
        use super::macos_coreml::AppleAneCoreMlExecutor;
        use crate::npu::{ArtifactCache, NpuSession, probe_npu};
        use dubu_core::core::{NpuCalibration, NpuMode, NpuOffloadConfig};
        use dubu_kernels::kernels::{BackendPreference, Device};
        use dubu_models::models::npu_bridge::linear_pair_gpu_npu;
        use dubu_models::models::scratch::WeightMatrix;
        use std::sync::Arc;

        let dev = Device::init(BackendPreference::Auto).expect("init Metal device");
        let tmp = tempfile::tempdir().unwrap();
        let exec =
            AppleAneCoreMlExecutor::try_new("test-ane-split", Some(tmp.path().to_path_buf()))
                .expect("init AppleAneCoreMlExecutor");
        let cap = probe_npu();
        assert!(cap.available && cap.supports_raw_gemm);

        let cfg = NpuOffloadConfig {
            mode: NpuMode::Hybrid,
            prefill_min_batch: 32,
            parallel_split: true,
            min_speedup_ratio: 1.0,
            ..NpuOffloadConfig::default()
        };
        let cal = NpuCalibration {
            hardware_fingerprint: cap.fingerprint.clone(),
            gpu_prefill_gflops: 1500.0,
            npu_prefill_gflops: 2800.0,
            handoff_overhead_us: 150.0,
            recommended_prefill_min_batch: 32,
            ..NpuCalibration::default()
        };
        let cache = ArtifactCache::new(tmp.path());
        let session = NpuSession::from_parts(cap, cfg, cal, cache, Some(Arc::new(exec)));

        // Shape chosen so batch*rows*cols >= 128*2048*2048/4 -> wait: Hybrid parallel split
        // requires mac_work >= 128 * 2048 * 2048 = 536_870_912: 128 * 2048 * 2048 satisfies it!
        let (batch, rows, cols) = (128usize, 2048usize, 2048usize);
        let w1: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 13) % 41) as f32 - 20.0) * 0.005)
            .collect();
        let w2: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 17) % 37) as f32 - 18.0) * 0.005)
            .collect();
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 7) % 31) as f32 - 15.0) * 0.005)
            .collect();

        let wa = WeightMatrix::F32 {
            buf: dev.create_f32(&w1),
            rows,
            cols,
        };
        let wb = WeightMatrix::F32 {
            buf: dev.create_f32(&w2),
            rows,
            cols,
        };
        let x_buf = dev.create_f32(&x);
        let partial = dev.empty_f32(batch * cols.max(rows) * 4);
        let ref_a = dev.empty_f32(batch * rows);
        let ref_b = dev.empty_f32(batch * rows);
        wa.linear(&dev, &x_buf, &ref_a, &partial, batch);
        wb.linear(&dev, &x_buf, &ref_b, &partial, batch);

        let out_a = dev.empty_f32(batch * rows);
        let out_b = dev.empty_f32(batch * rows);
        linear_pair_gpu_npu(
            &dev,
            Some(&session),
            &wa,
            &wb,
            &x_buf,
            &out_a,
            &out_b,
            &partial,
            batch,
            false,
        );

        let ga = dev.read_f32(&ref_a).unwrap();
        let gb = dev.read_f32(&ref_b).unwrap();
        let ca = dev.read_f32(&out_a).unwrap();
        let cb = dev.read_f32(&out_b).unwrap();
        let err_a = ga
            .iter()
            .zip(ca.iter())
            .map(|(u, v)| (u - v).abs())
            .fold(0.0f32, f32::max);
        let err_b = gb
            .iter()
            .zip(cb.iter())
            .map(|(u, v)| (u - v).abs())
            .fold(0.0f32, f32::max);
        let st = session.stats();
        println!(
            "[apple-ane-concurrent-split] shape=[{batch}x{cols}x{rows}] gemm_ops={} concurrent={} fallbacks={} err_a={err_a:.6} err_b={err_b:.6}",
            st.gemm_ops_offloaded, st.concurrent_branch_ops, st.fallback_count
        );
        assert!(
            st.gemm_ops_offloaded >= 1,
            "expected gemm_ops_offloaded >= 1"
        );
        assert!(
            st.concurrent_branch_ops >= 1,
            "expected concurrent_branch_ops >= 1"
        );
        assert_eq!(st.fallback_count, 0, "expected zero fallbacks");
        assert!(err_a < 1e-2 && err_b < 1e-2, "err_a={err_a} err_b={err_b}");
    }
}

#[cfg(test)]
mod metal_mpp_canary_tests {
    use super::*;

    fn small_config() -> MetalMppCanaryConfig {
        MetalMppCanaryConfig {
            matrix_size: 16,
            max_abs_tol: 1.0e-2,
            seed: 7,
        }
    }

    #[test]
    fn default_config_is_1024_with_tolerance() {
        let cfg = MetalMppCanaryConfig::default();
        assert_eq!(cfg.matrix_size, 1024);
        assert!(cfg.max_abs_tol > 0.0);
        assert_eq!(METAL_MPP_CANARY_MATRIX, 1024);
    }

    #[test]
    fn canary_pass_matches_reference_within_tolerance() {
        let cfg = small_config();
        let (a, b) = metal_mpp_canary_synthetic_inputs(&cfg);
        let expected = reference_metal_mpp_gemm(&a, &b, cfg.matrix_size);
        let result = verify_metal4_mpp_canary_output(&cfg, &expected, &expected);
        assert_eq!(result.status, MetalMppCanaryStatus::Pass);
        assert!(result.is_pass());
        assert_eq!(result.issue, None);
        assert!(result.warning.is_none());
        assert!(result.max_abs_err <= cfg.max_abs_tol);
    }

    #[test]
    fn canary_runner_pass_path() {
        let cfg = small_config();
        let result = run_metal4_mpp_canary_with_runner(&cfg, true, |a, b, n| {
            Ok(reference_metal_mpp_gemm(a, b, n))
        });
        assert_eq!(result.status, MetalMppCanaryStatus::Pass);
        assert!(result.warning.is_none());
    }

    #[test]
    fn canary_numerical_mismatch_warns_and_falls_back() {
        let cfg = small_config();
        let (a, b) = metal_mpp_canary_synthetic_inputs(&cfg);
        let expected = reference_metal_mpp_gemm(&a, &b, cfg.matrix_size);
        let mut actual = expected.clone();
        actual[0] += 1.0;
        let result = verify_metal4_mpp_canary_output(&cfg, &expected, &actual);
        assert_eq!(result.status, MetalMppCanaryStatus::FallbackWarn);
        assert!(!result.is_pass());
        assert_eq!(result.issue, Some(MetalMppCanaryIssue::NumericalMismatch));
        assert!(result.max_abs_err > cfg.max_abs_tol);
        let warning = result.warning.as_deref().expect("explicit warning");
        assert!(warning.contains("FallbackWarn"));
        assert!(warning.contains("NumericalMismatch"));
        assert!(warning.contains("fallback"));
        assert!(result.reason.contains("NumericalMismatch"));
    }

    #[test]
    fn canary_non_finite_rejects_nan_and_inf() {
        let cfg = small_config();
        let (a, b) = metal_mpp_canary_synthetic_inputs(&cfg);
        let expected = reference_metal_mpp_gemm(&a, &b, cfg.matrix_size);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut actual = expected.clone();
            actual[3] = bad;
            let result = verify_metal4_mpp_canary_output(&cfg, &expected, &actual);
            assert_eq!(result.status, MetalMppCanaryStatus::FallbackWarn);
            assert_eq!(result.issue, Some(MetalMppCanaryIssue::NonFinite));
            let warning = result.warning.as_deref().expect("explicit warning");
            assert!(warning.contains("FallbackWarn"));
            assert!(warning.contains("NonFinite"));
        }
    }

    #[test]
    fn canary_unsupported_platform_warns_without_silent_fallback() {
        let cfg = small_config();
        let result = run_metal4_mpp_startup_canary_for_platform(&cfg, false);
        assert_eq!(result.status, MetalMppCanaryStatus::FallbackWarn);
        assert_eq!(result.issue, Some(MetalMppCanaryIssue::UnsupportedPlatform));
        let warning = result.warning.as_deref().expect("explicit warning");
        assert!(warning.contains("FallbackWarn"));
        assert!(warning.contains("UnsupportedPlatform"));
        assert!(warning.contains("macOS aarch64"));
        assert!(result.reason.contains("UnsupportedPlatform"));

        let called = std::cell::Cell::new(false);
        let runner_result = run_metal4_mpp_canary_with_runner(&cfg, false, |_, _, _| {
            called.set(true);
            Ok(Vec::new())
        });
        assert!(!called.get());
        assert_eq!(
            runner_result.issue,
            Some(MetalMppCanaryIssue::UnsupportedPlatform)
        );
    }

    #[test]
    fn canary_shape_mismatch_and_backend_error_warn() {
        let cfg = small_config();
        let short = vec![0.0f32; 3];
        let result = verify_metal4_mpp_canary_output(&cfg, &short, &short);
        assert_eq!(result.status, MetalMppCanaryStatus::FallbackWarn);
        assert_eq!(result.issue, Some(MetalMppCanaryIssue::ShapeMismatch));
        assert!(result.warning.is_some());

        let err_result = run_metal4_mpp_canary_with_runner(&cfg, true, |_, _, _| {
            Err("mpp command buffer failed".to_owned())
        });
        assert_eq!(err_result.status, MetalMppCanaryStatus::FallbackWarn);
        assert_eq!(err_result.issue, Some(MetalMppCanaryIssue::BackendError));
        assert!(
            err_result
                .warning
                .as_deref()
                .is_some_and(|w| w.contains("BackendError"))
        );
    }
}
