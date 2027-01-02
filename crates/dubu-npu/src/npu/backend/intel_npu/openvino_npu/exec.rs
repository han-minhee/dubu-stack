use std::collections::HashMap;
use std::ffi::{CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use rayon::prelude::*;

use super::super::{
    IntelOpenVinoDeviceInfo, IntelScratchBuffers, OvWrapperOverheadStats, discover_openvino_c_lib,
    pack_w8_weights_per_channel_kn, plan_intel_kn_tiles, quantize_activations_per_row_i8,
    unpack_q4_to_w4a16_kn,
};
use super::{
    BoundF16HostTensor, EXPORT_TMP_SEQ, INTEL_MATMUL_BUCKETS, OV_ELEMENT_F16, OV_ELEMENT_I8,
    OV_STATUS_OK, OvCompiledModelHandle, OvCompiledSession, OvCompiledSessionState, OvCoreHandle,
    OvFns, OvInferRequestHandle, OvProperty, OvShape, OvTensorGuard, SHARED_OV_CORE, SHARED_OV_FNS,
    SHARED_OV_INFO, SessionHostBuffers, SessionKey, SessionKind, accumulate_f16_tile_into_f32,
    current_power_profile_id,
};
use crate::npu::cache::{ArtifactCache, ArtifactKey, CompiledArtifact};
use crate::npu::error::{NpuError, Result};
use crate::npu::onnx_proto::{
    build_fp16_dual_matmul_model, build_fp16_matmul_model, build_w4a16_dequant_matmul_model,
    build_w8a8_matmul_model,
};
use dubu_core::core::{f16_bits_to_f32, f32_to_f16_bits};

/// Live Intel NPU GEMM executor backed by dynamically loaded OpenVINO C runtime (`openvino_c`).
///
/// Compiles pure-Rust ONNX IR v9 / opset 19 FP16 single and dual MatMul graphs directly onto
/// OpenVINO `"NPU"` (with `PERFORMANCE_HINT=LATENCY`, `NPU_TURBO=YES`), persists compiled blobs
/// in [`ArtifactCache`], and tiles large LLM FFN dimensions cleanly onto canonical static shapes.
///
/// Note: Field order is load-bearing — `sessions` MUST drop BEFORE `core`, which drops BEFORE `fns`.
pub struct IntelOpenVinoNpuExecutor {
    pub(super) sessions: Mutex<HashMap<SessionKey, Arc<OvCompiledSession>>>,
    pub(super) scratch: Mutex<IntelScratchBuffers>,
    overhead: Mutex<OvWrapperOverheadStats>,
    core: Arc<OvCoreHandle>,
    pub(super) fns: Arc<OvFns>,
    pub(super) device_info: IntelOpenVinoDeviceInfo,
    hw_fingerprint: String,
    pub(super) cache: ArtifactCache,
    pub(super) quant_q4_unsupported: AtomicBool,
    pub(super) quant_q8_unsupported: AtomicBool,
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
            if SHARED_OV_INFO.set(probed.clone()).is_ok() {
                tracing::info!(
                    device = %probed.full_device_name,
                    driver = ?probed.driver_version,
                    mem_bytes = ?probed.total_mem_bytes,
                    has_remote_context_usm = probed.has_remote_context_usm,
                    "probed Intel OpenVINO NPU device"
                );
            }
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
            scratch: Mutex::new(IntelScratchBuffers::default()),
            overhead: Mutex::new(OvWrapperOverheadStats::default()),
            core,
            fns,
            device_info,
            hw_fingerprint: resolved_fp,
            cache: ArtifactCache::new(resolved_cache_dir),
            quant_q4_unsupported: AtomicBool::new(false),
            quant_q8_unsupported: AtomicBool::new(false),
        })
    }

    pub fn device_info(&self) -> &IntelOpenVinoDeviceInfo {
        &self.device_info
    }

    /// Cumulative OpenVINO wrapper overhead counters (pack/copy, infer, unpack/stitch).
    pub fn ov_wrapper_overhead_stats(&self) -> OvWrapperOverheadStats {
        *self
            .overhead
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Reset wrapper overhead counters for a clean benchmark window on win02.
    pub fn reset_ov_wrapper_overhead_stats(&self) {
        *self
            .overhead
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = OvWrapperOverheadStats::default();
    }

    /// Formatted wrapper overhead telemetry line (also emitted under `DUBU_NPU_PROFILE=1`).
    pub fn ov_wrapper_overhead_telemetry(&self) -> String {
        self.ov_wrapper_overhead_stats().telemetry_line()
    }

    fn record_ov_tile(&self, pack_ns: u64, infer_ns: u64, unpack_ns: u64) {
        self.overhead
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .record_tile(pack_ns, infer_ns, unpack_ns);
    }

    fn add_ov_pack_ns(&self, ns: u64) {
        self.overhead
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .add_pack_ns(ns);
    }

    fn add_ov_unpack_ns(&self, ns: u64) {
        self.overhead
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .add_unpack_ns(ns);
    }

    fn select_m_bucket(m: usize) -> usize {
        INTEL_MATMUL_BUCKETS
            .iter()
            .copied()
            .find(|&b| b >= m)
            .unwrap_or(256)
    }

    fn artifact_key(&self, key: SessionKey) -> ArtifactKey {
        let ptag = match key.perf_profile {
            0 => "eco",
            1 => "maxeff",
            3 => "maxperf",
            _ => "balanced",
        };
        let (model_sha256, quant_tag) = match key.kind {
            SessionKind::Single => (
                format!("intel_ov_mm_{ptag}_m{}_k{}_n{}", key.m, key.k, key.n),
                "f16",
            ),
            SessionKind::Dual => (
                format!("intel_ov_dual_{ptag}_m{}_k{}_n{}", key.m, key.k, key.n),
                "f16",
            ),
            SessionKind::Q4A16 { block_size } => (
                format!(
                    "intel_ov_q4a16_{ptag}_bs{block_size}_m{}_k{}_n{}",
                    key.m, key.k, key.n
                ),
                "q4a16",
            ),
            SessionKind::W8A8 => (
                format!("intel_ov_w8a8_{ptag}_m{}_k{}_n{}", key.m, key.k, key.n),
                "w8a8",
            ),
        };
        ArtifactKey {
            model_sha256,
            hw_fingerprint: self.hw_fingerprint.clone(),
            shape_bucket: format!("m{}_k{}_n{}", key.m, key.k, key.n),
            quant_tag: quant_tag.to_owned(),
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
        let tmp_path =
            std::env::temp_dir().join(format!("dubu_ov_npu_{}_{}.blob", std::process::id(), seq));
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

        let model_bytes = match key.kind {
            SessionKind::Single => build_fp16_matmul_model(key.m, key.k, key.n),
            SessionKind::Dual => build_fp16_dual_matmul_model(key.m, key.k, key.n),
            SessionKind::Q4A16 { block_size } => {
                build_w4a16_dequant_matmul_model(key.m, key.k, key.n, block_size)
            }
            SessionKind::W8A8 => build_w8a8_matmul_model(key.m, key.k, key.n),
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
            let (perf_hint, npu_turbo) = match crate::npu::backend::active_npu_power_profile() {
                dubu_core::core::NpuPowerProfile::Eco
                | dubu_core::core::NpuPowerProfile::MaxEfficiency => {
                    (c"CUMULATIVE_THROUGHPUT".as_ptr(), c"NO".as_ptr())
                }
                dubu_core::core::NpuPowerProfile::Balanced => (c"LATENCY".as_ptr(), c"NO".as_ptr()),
                dubu_core::core::NpuPowerProfile::MaxPerf => (c"LATENCY".as_ptr(), c"YES".as_ptr()),
            };
            let props = [
                OvProperty {
                    key: c"PERFORMANCE_HINT".as_ptr(),
                    value: perf_hint,
                },
                OvProperty {
                    key: c"NPU_TURBO".as_ptr(),
                    value: npu_turbo,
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

    fn try_bind_fp16_host_buffers(
        &self,
        req: *mut c_void,
        key: SessionKey,
    ) -> Option<SessionHostBuffers> {
        let is_dual = match key.kind {
            SessionKind::Single => false,
            SessionKind::Dual => true,
            SessionKind::Q4A16 { .. } | SessionKind::W8A8 => return None,
        };
        let x = BoundF16HostTensor::new(&self.fns, key.m, key.k).ok()?;
        let w0 = BoundF16HostTensor::new(&self.fns, key.k, key.n).ok()?;
        let w1 = if is_dual {
            Some(BoundF16HostTensor::new(&self.fns, key.k, key.n).ok()?)
        } else {
            None
        };

        if unsafe { (self.fns.set_input_tensor_by_index)(req, 0, x.tensor.tensor) } != OV_STATUS_OK
            || unsafe { (self.fns.set_input_tensor_by_index)(req, 1, w0.tensor.tensor) }
                != OV_STATUS_OK
        {
            return None;
        }
        if let Some(ref w1_buf) = w1
            && unsafe { (self.fns.set_input_tensor_by_index)(req, 2, w1_buf.tensor.tensor) }
                != OV_STATUS_OK
        {
            return None;
        }

        let mut y0 = None;
        let mut y1 = None;
        if let Some(set_out) = self.fns.set_output_tensor_by_index
            && let Ok(y0_buf) = BoundF16HostTensor::new(&self.fns, key.m, key.n)
            && unsafe { set_out(req, 0, y0_buf.tensor.tensor) } == OV_STATUS_OK
        {
            y0 = Some(y0_buf);
            if is_dual
                && let Ok(y1_buf) = BoundF16HostTensor::new(&self.fns, key.m, key.n)
                && unsafe { set_out(req, 1, y1_buf.tensor.tensor) } == OV_STATUS_OK
            {
                y1 = Some(y1_buf);
            }
        }

        Some(SessionHostBuffers { x, w0, w1, y0, y1 })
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
        let rc = unsafe { (self.fns.create_infer_request)(compiled.compiled, &raw mut raw_req) };
        self.fns
            .check(rc, "ov_compiled_model_create_infer_request")?;
        if raw_req.is_null() {
            return Err(NpuError::CompileFailed(
                "OpenVINO returned null ov_infer_request_t".into(),
            ));
        }

        let host_bufs = self.try_bind_fp16_host_buffers(raw_req, key);
        let session = Arc::new(OvCompiledSession {
            state: Mutex::new(OvCompiledSessionState {
                infer_req: OvInferRequestHandle {
                    req: raw_req,
                    fns: Arc::clone(&self.fns),
                },
                host_bufs,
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

    fn wrap_host_tensor(
        &self,
        elem_type: c_int,
        ptr: *mut c_void,
        dims: &mut [i64],
    ) -> Result<OvTensorGuard> {
        let mut raw: *mut c_void = core::ptr::null_mut();
        let shape = OvShape {
            rank: dims.len() as i64,
            dims: dims.as_mut_ptr(),
        };
        let rc =
            unsafe { (self.fns.tensor_create_from_host_ptr)(elem_type, shape, ptr, &raw mut raw) };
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

    fn wrap_f16_host_tensor(&self, data: &[u16], dims: &mut [i64; 2]) -> Result<OvTensorGuard> {
        self.wrap_host_tensor(OV_ELEMENT_F16, data.as_ptr() as *mut c_void, dims)
    }

    fn read_output_f16_with<R>(
        &self,
        req: *mut c_void,
        output_idx: usize,
        elems: usize,
        f: impl FnOnce(&[u16]) -> R,
    ) -> Result<R> {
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
        Ok(f(slice))
    }

    fn read_output_f16(
        &self,
        req: *mut c_void,
        output_idx: usize,
        elems: usize,
    ) -> Result<Vec<u16>> {
        self.read_output_f16_with(req, output_idx, elems, |slice| slice.to_vec())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_single_bucket_f16_with<R>(
        &self,
        x_f16: &[u16],
        w_kn_f16: &[u16],
        m: usize,
        k: usize,
        n: usize,
        x_padded_buf: &mut Vec<u16>,
        consume: impl FnOnce(&[u16]) -> R,
    ) -> Result<R> {
        let bucket_m = Self::select_m_bucket(m);
        let sess = self.get_or_compile_session(SessionKey {
            kind: SessionKind::Single,
            m: bucket_m,
            k,
            n,
            perf_profile: current_power_profile_id(),
        })?;

        let mut state = sess
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let req_ptr = state.infer_req.req;
        if let Some(ref mut bufs) = state.host_bufs {
            let t_pack = std::time::Instant::now();
            bufs.x.backing[..m * k].copy_from_slice(&x_f16[..m * k]);
            if m < bucket_m {
                bufs.x.backing[m * k..].fill(0);
            }
            bufs.w0.backing[..k * n].copy_from_slice(&w_kn_f16[..k * n]);
            let pack_ns = t_pack.elapsed().as_nanos() as u64;
            let t_infer = std::time::Instant::now();
            let rc_run = unsafe { (self.fns.infer)(req_ptr) };
            let infer_ns = t_infer.elapsed().as_nanos() as u64;
            self.fns
                .check(rc_run, "ov_infer_request_infer(NPU MatMul)")?;
            let t_unpack = std::time::Instant::now();
            let out = if let Some(ref y0) = bufs.y0 {
                Ok(consume(&y0.backing[..m * n]))
            } else {
                self.read_output_f16_with(req_ptr, 0, m * n, consume)
            };
            let unpack_ns = t_unpack.elapsed().as_nanos() as u64;
            self.record_ov_tile(pack_ns, infer_ns, unpack_ns);
            if crate::npu::backend::npu_profile_enabled() {
                let us = infer_ns / 1_000;
                let gf =
                    (2.0 * (m as f64) * (k as f64) * (n as f64)) / ((us.max(1) as f64) * 1.0e3);
                eprintln!(
                    "[dubu-npu-profile] intel_npu op=single bucket_m={bucket_m} [{m}x{k}x{n}] pack_us={} exec={us}us unpack_us={} tflops={:.2}",
                    pack_ns / 1_000,
                    unpack_ns / 1_000,
                    gf / 1000.0
                );
            }
            return out;
        }

        let t_pack = std::time::Instant::now();
        let mut x_dims = [bucket_m as i64, k as i64];
        let mut w_dims = [k as i64, n as i64];
        let tx = if m == bucket_m {
            self.wrap_f16_host_tensor(&x_f16[..m * k], &mut x_dims)?
        } else {
            let need = bucket_m * k;
            if x_padded_buf.len() < need {
                x_padded_buf.resize(need, 0);
            }
            x_padded_buf[..m * k].copy_from_slice(&x_f16[..m * k]);
            x_padded_buf[m * k..need].fill(0);
            self.wrap_f16_host_tensor(&x_padded_buf[..need], &mut x_dims)?
        };
        let tw = self.wrap_f16_host_tensor(&w_kn_f16[..k * n], &mut w_dims)?;

        let rc0 =
            unsafe { (self.fns.set_input_tensor_by_index)(state.infer_req.req, 0, tx.tensor) };
        self.fns
            .check(rc0, "ov_infer_request_set_input_tensor(0)")?;
        let rc1 =
            unsafe { (self.fns.set_input_tensor_by_index)(state.infer_req.req, 1, tw.tensor) };
        self.fns
            .check(rc1, "ov_infer_request_set_input_tensor(1)")?;
        let pack_ns = t_pack.elapsed().as_nanos() as u64;
        let t_infer = std::time::Instant::now();
        let rc_run = unsafe { (self.fns.infer)(state.infer_req.req) };
        let infer_ns = t_infer.elapsed().as_nanos() as u64;
        self.fns
            .check(rc_run, "ov_infer_request_infer(NPU MatMul)")?;

        let t_unpack = std::time::Instant::now();
        let out = self.read_output_f16_with(state.infer_req.req, 0, m * n, consume)?;
        let unpack_ns = t_unpack.elapsed().as_nanos() as u64;
        self.record_ov_tile(pack_ns, infer_ns, unpack_ns);
        if crate::npu::backend::npu_profile_enabled() {
            let us = infer_ns / 1_000;
            let gf = (2.0 * (m as f64) * (k as f64) * (n as f64)) / ((us.max(1) as f64) * 1.0e3);
            eprintln!(
                "[dubu-npu-profile] intel_npu op=single_unbound bucket_m={bucket_m} [{m}x{k}x{n}] pack_us={} exec={us}us unpack_us={} tflops={:.2}",
                pack_ns / 1_000,
                unpack_ns / 1_000,
                gf / 1000.0
            );
        }
        drop(state);
        drop(tw);
        drop(tx);
        Ok(out)
    }

    fn run_single_bucket_f16(
        &self,
        x_f16: &[u16],
        w_kn_f16: &[u16],
        m: usize,
        k: usize,
        n: usize,
        x_padded_buf: &mut Vec<u16>,
    ) -> Result<Vec<u16>> {
        self.run_single_bucket_f16_with(x_f16, w_kn_f16, m, k, n, x_padded_buf, |s| s.to_vec())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_dual_bucket_f16_with<R>(
        &self,
        x_f16: &[u16],
        w0_kn_f16: &[u16],
        w1_kn_f16: &[u16],
        m: usize,
        k: usize,
        n: usize,
        x_padded_buf: &mut Vec<u16>,
        consume: impl FnOnce(&[u16], &[u16]) -> R,
    ) -> Result<R> {
        let bucket_m = Self::select_m_bucket(m);
        let sess = self.get_or_compile_session(SessionKey {
            kind: SessionKind::Dual,
            m: bucket_m,
            k,
            n,
            perf_profile: current_power_profile_id(),
        })?;

        let mut state = sess
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let req_ptr = state.infer_req.req;
        if let Some(ref mut bufs) = state.host_bufs
            && let Some(ref mut w1_buf) = bufs.w1
        {
            let t_pack = std::time::Instant::now();
            bufs.x.backing[..m * k].copy_from_slice(&x_f16[..m * k]);
            if m < bucket_m {
                bufs.x.backing[m * k..].fill(0);
            }
            bufs.w0.backing[..k * n].copy_from_slice(&w0_kn_f16[..k * n]);
            w1_buf.backing[..k * n].copy_from_slice(&w1_kn_f16[..k * n]);
            let pack_ns = t_pack.elapsed().as_nanos() as u64;
            let t_infer = std::time::Instant::now();
            let rc_run = unsafe { (self.fns.infer)(req_ptr) };
            let infer_ns = t_infer.elapsed().as_nanos() as u64;
            self.fns
                .check(rc_run, "ov_infer_request_infer(NPU DualMatMul)")?;
            let t_unpack = std::time::Instant::now();
            let out = if let (Some(y0), Some(y1)) = (bufs.y0.as_ref(), bufs.y1.as_ref()) {
                Ok(consume(&y0.backing[..m * n], &y1.backing[..m * n]))
            } else {
                let y0 = self.read_output_f16(req_ptr, 0, m * n)?;
                let y1 = self.read_output_f16(req_ptr, 1, m * n)?;
                Ok(consume(&y0, &y1))
            };
            let unpack_ns = t_unpack.elapsed().as_nanos() as u64;
            self.record_ov_tile(pack_ns, infer_ns, unpack_ns);
            if crate::npu::backend::npu_profile_enabled() {
                eprintln!(
                    "[dubu-npu-profile] intel_npu op=dual bucket_m={bucket_m} [{m}x{k}x{n}] pack_us={} exec={}us unpack_us={}",
                    pack_ns / 1_000,
                    infer_ns / 1_000,
                    unpack_ns / 1_000
                );
            }
            return out;
        }

        let t_pack = std::time::Instant::now();
        let mut x_dims = [bucket_m as i64, k as i64];
        let mut w0_dims = [k as i64, n as i64];
        let mut w1_dims = [k as i64, n as i64];
        let tx = if m == bucket_m {
            self.wrap_f16_host_tensor(&x_f16[..m * k], &mut x_dims)?
        } else {
            let need = bucket_m * k;
            if x_padded_buf.len() < need {
                x_padded_buf.resize(need, 0);
            }
            x_padded_buf[..m * k].copy_from_slice(&x_f16[..m * k]);
            x_padded_buf[m * k..need].fill(0);
            self.wrap_f16_host_tensor(&x_padded_buf[..need], &mut x_dims)?
        };
        let tw0 = self.wrap_f16_host_tensor(&w0_kn_f16[..k * n], &mut w0_dims)?;
        let tw1 = self.wrap_f16_host_tensor(&w1_kn_f16[..k * n], &mut w1_dims)?;

        let rc0 =
            unsafe { (self.fns.set_input_tensor_by_index)(state.infer_req.req, 0, tx.tensor) };
        self.fns
            .check(rc0, "ov_infer_request_set_input_tensor(0)")?;
        let rc1 =
            unsafe { (self.fns.set_input_tensor_by_index)(state.infer_req.req, 1, tw0.tensor) };
        self.fns
            .check(rc1, "ov_infer_request_set_input_tensor(1)")?;
        let rc2 =
            unsafe { (self.fns.set_input_tensor_by_index)(state.infer_req.req, 2, tw1.tensor) };
        self.fns
            .check(rc2, "ov_infer_request_set_input_tensor(2)")?;
        let pack_ns = t_pack.elapsed().as_nanos() as u64;
        let t_infer = std::time::Instant::now();
        let rc_run = unsafe { (self.fns.infer)(state.infer_req.req) };
        let infer_ns = t_infer.elapsed().as_nanos() as u64;
        self.fns
            .check(rc_run, "ov_infer_request_infer(NPU DualMatMul)")?;

        let t_unpack = std::time::Instant::now();
        let y0 = self.read_output_f16(state.infer_req.req, 0, m * n)?;
        let y1 = self.read_output_f16(state.infer_req.req, 1, m * n)?;
        let out = consume(&y0, &y1);
        let unpack_ns = t_unpack.elapsed().as_nanos() as u64;
        self.record_ov_tile(pack_ns, infer_ns, unpack_ns);
        if crate::npu::backend::npu_profile_enabled() {
            eprintln!(
                "[dubu-npu-profile] intel_npu op=dual_unbound bucket_m={bucket_m} [{m}x{k}x{n}] pack_us={} exec={}us unpack_us={}",
                pack_ns / 1_000,
                infer_ns / 1_000,
                unpack_ns / 1_000
            );
        }
        drop(state);
        drop(tw1);
        drop(tw0);
        drop(tx);
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_run_q4a16(
        &self,
        x_f32: &[f32],
        w_q4_packed: &[u8],
        w_scales_f16: &[u16],
        m: usize,
        k: usize,
        n: usize,
        bs: usize,
    ) -> Result<Vec<f32>> {
        let (w_q_kn, w_scale_kn) = unpack_q4_to_w4a16_kn(w_q4_packed, w_scales_f16, k, n, bs)?;
        let k_blocks = k.div_ceil(bs);
        let mut out_f32 = vec![0.0f32; m * n];
        let mut row = 0;
        while row < m {
            let cm = (m - row).min(256);
            let bucket_m = Self::select_m_bucket(cm);
            let sess = self.get_or_compile_session(SessionKey {
                kind: SessionKind::Q4A16 { block_size: bs },
                m: bucket_m,
                k,
                n,
                perf_profile: current_power_profile_id(),
            })?;

            let t_pack = std::time::Instant::now();
            let mut scratch = self
                .scratch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let x_pad = scratch.ensure_x_padded(bucket_m * k);
            x_pad[..cm * k]
                .par_iter_mut()
                .zip(x_f32[row * k..(row + cm) * k].par_iter())
                .for_each(|(d, &v)| *d = f32_to_f16_bits(v));
            if cm < bucket_m {
                x_pad[cm * k..].fill(0);
            }

            let mut x_dims = [bucket_m as i64, k as i64];
            let mut wq_dims = [k as i64, n as i64];
            let mut ws_dims = [k_blocks as i64, n as i64];
            let tx =
                self.wrap_host_tensor(OV_ELEMENT_F16, x_pad.as_ptr() as *mut c_void, &mut x_dims)?;
            let twq =
                self.wrap_host_tensor(OV_ELEMENT_I8, w_q_kn.as_ptr() as *mut c_void, &mut wq_dims)?;
            let tws = self.wrap_host_tensor(
                OV_ELEMENT_F16,
                w_scale_kn.as_ptr() as *mut c_void,
                &mut ws_dims,
            )?;

            let state = sess
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let rc0 =
                unsafe { (self.fns.set_input_tensor_by_index)(state.infer_req.req, 0, tx.tensor) };
            self.fns
                .check(rc0, "ov_infer_request_set_input_tensor(Q4 X)")?;
            let rc1 =
                unsafe { (self.fns.set_input_tensor_by_index)(state.infer_req.req, 1, twq.tensor) };
            self.fns
                .check(rc1, "ov_infer_request_set_input_tensor(Q4 W_q)")?;
            let rc2 =
                unsafe { (self.fns.set_input_tensor_by_index)(state.infer_req.req, 2, tws.tensor) };
            self.fns
                .check(rc2, "ov_infer_request_set_input_tensor(Q4 W_scale)")?;
            let pack_ns = t_pack.elapsed().as_nanos() as u64;
            let t_infer = std::time::Instant::now();
            let rc_run = unsafe { (self.fns.infer)(state.infer_req.req) };
            let infer_ns = t_infer.elapsed().as_nanos() as u64;
            self.fns
                .check(rc_run, "ov_infer_request_infer(NPU W4A16)")?;
            let t_unpack = std::time::Instant::now();
            self.read_output_f16_with(state.infer_req.req, 0, cm * n, |y_slice| {
                out_f32[row * n..(row + cm) * n]
                    .par_iter_mut()
                    .zip(y_slice.par_iter())
                    .for_each(|(d, &b)| *d = f16_bits_to_f32(b));
            })?;
            let unpack_ns = t_unpack.elapsed().as_nanos() as u64;
            self.record_ov_tile(pack_ns, infer_ns, unpack_ns);
            drop(state);
            drop(tws);
            drop(twq);
            drop(tx);
            drop(scratch);
            row += cm;
        }
        Ok(out_f32)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_run_w8a8(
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
            let cm = (m - row).min(256);
            let bucket_m = Self::select_m_bucket(cm);
            let sess = self.get_or_compile_session(SessionKey {
                kind: SessionKind::W8A8,
                m: bucket_m,
                k,
                n,
                perf_profile: current_power_profile_id(),
            })?;
            let t_pack = std::time::Instant::now();
            let (x_q, x_scale) =
                quantize_activations_per_row_i8(&x_f32[row * k..(row + cm) * k], cm, bucket_m, k);

            let mut xq_dims = [bucket_m as i64, k as i64];
            let mut xs_dims = [bucket_m as i64];
            let mut wq_dims = [k as i64, n as i64];
            let mut ws_dims = [n as i64];
            let txq =
                self.wrap_host_tensor(OV_ELEMENT_I8, x_q.as_ptr() as *mut c_void, &mut xq_dims)?;
            let txs = self.wrap_host_tensor(
                OV_ELEMENT_F16,
                x_scale.as_ptr() as *mut c_void,
                &mut xs_dims,
            )?;
            let twq =
                self.wrap_host_tensor(OV_ELEMENT_I8, w_q_kn.as_ptr() as *mut c_void, &mut wq_dims)?;
            let tws = self.wrap_host_tensor(
                OV_ELEMENT_F16,
                w_scale_n.as_ptr() as *mut c_void,
                &mut ws_dims,
            )?;

            let state = sess
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let rc0 =
                unsafe { (self.fns.set_input_tensor_by_index)(state.infer_req.req, 0, txq.tensor) };
            self.fns
                .check(rc0, "ov_infer_request_set_input_tensor(W8A8 X_q)")?;
            let rc1 =
                unsafe { (self.fns.set_input_tensor_by_index)(state.infer_req.req, 1, txs.tensor) };
            self.fns
                .check(rc1, "ov_infer_request_set_input_tensor(W8A8 X_scale)")?;
            let rc2 =
                unsafe { (self.fns.set_input_tensor_by_index)(state.infer_req.req, 2, twq.tensor) };
            self.fns
                .check(rc2, "ov_infer_request_set_input_tensor(W8A8 W_q)")?;
            let rc3 =
                unsafe { (self.fns.set_input_tensor_by_index)(state.infer_req.req, 3, tws.tensor) };
            self.fns
                .check(rc3, "ov_infer_request_set_input_tensor(W8A8 W_scale)")?;
            let pack_ns = t_pack.elapsed().as_nanos() as u64;
            let t_infer = std::time::Instant::now();
            let rc_run = unsafe { (self.fns.infer)(state.infer_req.req) };
            let infer_ns = t_infer.elapsed().as_nanos() as u64;
            self.fns.check(rc_run, "ov_infer_request_infer(NPU W8A8)")?;
            let t_unpack = std::time::Instant::now();
            self.read_output_f16_with(state.infer_req.req, 0, cm * n, |y_slice| {
                out_f32[row * n..(row + cm) * n]
                    .par_iter_mut()
                    .zip(y_slice.par_iter())
                    .for_each(|(d, &b)| *d = f16_bits_to_f32(b));
            })?;
            let unpack_ns = t_unpack.elapsed().as_nanos() as u64;
            self.record_ov_tile(pack_ns, infer_ns, unpack_ns);
            drop(state);
            drop(tws);
            drop(twq);
            drop(txs);
            drop(txq);
            row += cm;
        }
        Ok(out_f32)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_f16_inner(
        &self,
        x_f16: &[u16],
        w_kn_f16: &[u16],
        m: usize,
        k: usize,
        n: usize,
        x_padded_buf: &mut Vec<u16>,
        x_tile_buf: &mut Vec<u16>,
        w_tile_buf: &mut Vec<u16>,
    ) -> Result<Vec<u16>> {
        if x_f16.len() < m * k || w_kn_f16.len() < k * n {
            return Err(NpuError::ShapeMismatch(format!(
                "Intel NPU f16 input len mismatch for [{m}x{k}x{n}]"
            )));
        }
        if m == 0 || k == 0 || n == 0 {
            return Ok(Vec::new());
        }

        let plan = plan_intel_kn_tiles(k, n);
        if plan.is_identity_single() {
            if m <= 256 {
                return self.run_single_bucket_f16(x_f16, w_kn_f16, m, k, n, x_padded_buf);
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
                    x_padded_buf,
                )?;
                out.extend_from_slice(&y);
                row += chunk;
            }
            return Ok(out);
        }

        // Canonical static 2048/4096 K/N slice tiling: pack each slice into a zero-padded
        // static-shaped scratch tile, execute on a canonical compiled graph, and stitch the
        // partial results in deterministic f32 order (n_slices outer, k_slices inner).
        let max_k_static = plan.max_static_k().max(1);
        let max_n_static = plan.max_static_n().max(1);
        let x_tile_len = 256usize.saturating_mul(max_k_static);
        if x_tile_buf.len() < x_tile_len {
            x_tile_buf.resize(x_tile_len, 0);
        }
        let w_tile_len = max_k_static.saturating_mul(max_n_static);
        if w_tile_buf.len() < w_tile_len {
            w_tile_buf.resize(w_tile_len, 0);
        }

        let mut acc_f32 = vec![0.0f32; m * n];
        let mut pack_extra_ns = 0u64;
        let mut unpack_extra_ns = 0u64;

        let mut m0 = 0;
        while m0 < m {
            let cm = (m - m0).min(256);
            for ns in &plan.n_slices {
                let n_static = ns.static_dim;
                for ks in &plan.k_slices {
                    let k_static = ks.static_dim;
                    let t_pack = std::time::Instant::now();
                    {
                        let x_slice = &mut x_tile_buf[..cm * k_static];
                        for r in 0..cm {
                            let dst = &mut x_slice[r * k_static..(r + 1) * k_static];
                            let src =
                                &x_f16[(m0 + r) * k + ks.offset..(m0 + r) * k + ks.offset + ks.len];
                            dst[..ks.len].copy_from_slice(src);
                            if ks.len < k_static {
                                dst[ks.len..].fill(0);
                            }
                        }
                    }
                    {
                        let w_slice = &mut w_tile_buf[..k_static * n_static];
                        for kr in 0..k_static {
                            let dst = &mut w_slice[kr * n_static..(kr + 1) * n_static];
                            if kr < ks.len {
                                let src = &w_kn_f16[(ks.offset + kr) * n + ns.offset
                                    ..(ks.offset + kr) * n + ns.offset + ns.len];
                                dst[..ns.len].copy_from_slice(src);
                                if ns.len < n_static {
                                    dst[ns.len..].fill(0);
                                }
                            } else {
                                dst.fill(0);
                            }
                        }
                    }
                    pack_extra_ns += t_pack.elapsed().as_nanos() as u64;

                    let y_tile = self.run_single_bucket_f16(
                        &x_tile_buf[..cm * k_static],
                        &w_tile_buf[..k_static * n_static],
                        cm,
                        k_static,
                        n_static,
                        x_padded_buf,
                    )?;
                    let t_acc = std::time::Instant::now();
                    accumulate_f16_tile_into_f32(
                        &y_tile,
                        n_static,
                        &mut acc_f32,
                        n,
                        m0,
                        ns.offset,
                        cm,
                        ns.len,
                    );
                    unpack_extra_ns += t_acc.elapsed().as_nanos() as u64;
                }
            }
            m0 += cm;
        }

        let t_conv = std::time::Instant::now();
        let out: Vec<u16> = acc_f32.par_iter().map(|&v| f32_to_f16_bits(v)).collect();
        unpack_extra_ns += t_conv.elapsed().as_nanos() as u64;
        self.add_ov_pack_ns(pack_extra_ns);
        self.add_ov_unpack_ns(unpack_extra_ns);
        if crate::npu::backend::npu_profile_enabled() {
            eprintln!(
                "[dubu-npu-profile] intel_npu tiled shape=[{m}x{k}x{n}] mode={:?} k_tiles={} n_tiles={} tiles={} pack_us={} unpack_us={}",
                plan.mode,
                plan.k_slices.len(),
                plan.n_slices.len(),
                plan.total_tiles(),
                pack_extra_ns / 1_000,
                unpack_extra_ns / 1_000
            );
            eprintln!("{}", self.ov_wrapper_overhead_telemetry());
        }
        Ok(out)
    }

    /// Execute `out_f16[m, n] = x_f16[m, k] * w_kn_f16[k, n]`, tiling `M > 256` and arbitrary
    /// `K/N` onto canonical static 2048/4096 Intel NPU slices.
    pub fn execute_f16(
        &self,
        x_f16: &[u16],
        w_kn_f16: &[u16],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<u16>> {
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let IntelScratchBuffers {
            x_padded,
            x_tile_f16,
            w_tile_f16,
            ..
        } = &mut *scratch;
        self.execute_f16_inner(x_f16, w_kn_f16, m, k, n, x_padded, x_tile_f16, w_tile_f16)
    }
}
