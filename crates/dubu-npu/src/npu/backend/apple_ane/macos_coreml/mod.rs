mod gemm_impl;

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
    AneConversionScratch, AneSurfaceSlot, ane_aligned_stride, build_coreml_fp16_dual_matmul_model,
    build_coreml_fp16_matmul_model,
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
        let word =
            (c[0] as u64) | ((c[1] as u64) << 16) | ((c[2] as u64) << 32) | ((c[3] as u64) << 48);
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
    pub fn try_new(hw_fingerprint: impl Into<String>, cache_dir: Option<PathBuf>) -> Result<Self> {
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
                && h.resident_w
                    .is_some_and(|k| resident_weight_key_matches_header(k, w_kn_f16, cols, rows));
            (h.raw, rhit, matched, h.resident_w)
        };
        let computed_key = if run_hit {
            None
        } else if tile_run_id.is_none() && (header_match || w_kn_f16.len() <= MAX_AUTO_HASH_ELEMS) {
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
                let run_id = NEXT_TILE_RUN_ID.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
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
