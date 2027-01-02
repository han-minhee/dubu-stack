use std::collections::HashMap;
use std::ffi::{CStr, CString, OsStr, c_char, c_int, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::super::{
    QnnSessionKey as SessionKey, QnnSessionKind as SessionKind, QnnVtcmBudget,
    dequant_q4_packed_to_f16_kn, dequant_q8_to_f16_kn, make_q4_zero_points,
    pack_w8_weights_per_channel_kn, quant_graphs_enabled, quantize_activations_per_row_i8,
};
use super::{
    CachedWeightTiles, HTP_TIER_FULL_V81, HTP_TIER_LEGACY_NOSHM, HTP_TIER_LEGACY_VTCM8,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, ORT_ARENA_ALLOCATOR, ORT_DEVICE_ALLOCATOR,
    ORT_LOGGING_LEVEL_FATAL, ORT_MEM_TYPE_DEFAULT, OrtContextGuard, OrtFns, OrtSessionHandle,
    OrtValueGuard, QNN_MATMUL_BUCKETS, QNN_MAX_M_BUCKET, QNN_VTCM_TILE_CAP, SessionIoScratch,
    SharedMemPool, SharedTensor, SharedWeightCache, WeightTileCacheKey, accum_f16_tile_into_f32,
    discover_ort_qnn_dll, f16_bits_to_f32_slice, f32_to_f16_bits_slice, weight_content_fingerprint,
};
use crate::npu::backend::qnn_htp::detect_htp_arch;
use crate::npu::cache::ArtifactCache;
use crate::npu::error::{NpuError, Result};
use crate::npu::onnx_proto::{
    build_fp16_dual_matmul_model, build_fp16_matmul_model, build_matmul_nbits_model,
    build_w8a8_matmul_model,
};
use dubu_core::core::f32_to_f16_bits;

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
    pub(super) x_f16_scratch: Mutex<Vec<u16>>,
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
    pub(super) quant_q4_unsupported: AtomicBool,
    pub(super) quant_q8_unsupported: AtomicBool,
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
        let ptag = super::super::qnn_power_profile_tag(key.perf_profile);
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
            dubu_core::core::NpuPowerProfile::Balanced => c"sustained_high_performance".as_ptr(),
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
        let st_a = unsafe { (self.fns.create_allocator)(anchor.session, mem_info, &raw mut alloc) };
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
        let w0_val = match self.make_cpu_f16_tensor(&w0_kn_f16[..k * n], &[k as i64, n as i64]) {
            Ok(v) => v,
            Err(e) => {
                unsafe { (self.fns.release_value)(x_val) };
                return Err(e);
            }
        };
        let w1_val = match self.make_cpu_f16_tensor(&w1_kn_f16[..k * n], &[k as i64, n as i64]) {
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
            perf_profile: super::super::current_qnn_power_profile_id(),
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

    pub(super) fn execute_f32_out(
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
            perf_profile: super::super::current_qnn_power_profile_id(),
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
                        perf_profile: super::super::current_qnn_power_profile_id(),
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
                        perf_profile: super::super::current_qnn_power_profile_id(),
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
                perf_profile: super::super::current_qnn_power_profile_id(),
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

    pub(super) fn execute_dual_f32_out(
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
                    perf_profile: super::super::current_qnn_power_profile_id(),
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
            perf_profile: super::super::current_qnn_power_profile_id(),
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
                perf_profile: super::super::current_qnn_power_profile_id(),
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
    pub(super) fn try_run_q4_nbits(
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
                perf_profile: super::super::current_qnn_power_profile_id(),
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
    pub(super) fn try_run_q8_w8a8(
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
                perf_profile: super::super::current_qnn_power_profile_id(),
            };
            let sess = self.get_or_compile_session(key)?;
            let (x_q, x_scale) =
                quantize_activations_per_row_i8(&x_f32[row * k..(row + cm) * k], cm, bucket_m, k);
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
