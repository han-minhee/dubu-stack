mod exec;
mod gemm_impl;

pub use exec::AmdXrtGemmExecutor;

use std::ffi::{CString, c_char, c_int, c_uint, c_void};
use std::path::Path;
use std::sync::Arc;
#[cfg(feature = "hip")]
use std::sync::atomic::{AtomicBool, Ordering};

use crate::npu::error::{NpuError, Result};

use super::pack_w_bfp16_from_kn_f16;

#[cfg(feature = "hip")]
#[inline]
fn npu_profile_enabled() -> bool {
    crate::npu::backend::npu_profile_enabled()
}

type FnOpen = unsafe extern "C" fn(c_uint, *const c_char, *const c_char) -> *mut c_void;
type FnClose = unsafe extern "C" fn(*mut c_void);
type FnGroupId = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type FnBoAlloc = unsafe extern "C" fn(*mut c_void, usize, c_int) -> *mut c_void;
type FnBoMap = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type FnBoExport = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnBoSync = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type FnBoFree = unsafe extern "C" fn(*mut c_void);
type FnRunGemm = unsafe extern "C" fn(
    *mut c_void,
    u64,
    *const u32,
    usize,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
) -> c_int;

struct XrtBridgeFns {
    _lib: *mut c_void,
    open: FnOpen,
    close: FnClose,
    group_id: FnGroupId,
    bo_alloc: FnBoAlloc,
    bo_map: FnBoMap,
    bo_export: FnBoExport,
    bo_sync: FnBoSync,
    bo_free: FnBoFree,
    run_gemm: FnRunGemm,
}

// SAFETY: Function pointers come from an immutable dlopen handle never closed for process life.
unsafe impl Send for XrtBridgeFns {}
unsafe impl Sync for XrtBridgeFns {}

unsafe fn load_sym<T: Copy>(lib: *mut c_void, name: &str) -> Result<T> {
    let cname = CString::new(name)
        .map_err(|e| NpuError::RuntimeLoad(format!("invalid symbol name {name}: {e}")))?;
    let sym = unsafe { libc::dlsym(lib, cname.as_ptr()) };
    if sym.is_null() {
        return Err(NpuError::RuntimeLoad(format!(
            "dlsym({name}) returned null"
        )));
    }
    Ok(unsafe { core::mem::transmute_copy(&sym) })
}

impl XrtBridgeFns {
    fn load(path: &Path) -> Result<Self> {
        let cpath = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|e| NpuError::RuntimeLoad(format!("invalid bridge path: {e}")))?;
        let lib = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
        if lib.is_null() {
            let err = unsafe { libc::dlerror() };
            let msg = if err.is_null() {
                "unknown dlopen error".to_owned()
            } else {
                unsafe { std::ffi::CStr::from_ptr(err) }
                    .to_string_lossy()
                    .into_owned()
            };
            return Err(NpuError::RuntimeLoad(format!(
                "dlopen {}: {msg}",
                path.display()
            )));
        }
        Ok(Self {
            _lib: lib,
            open: unsafe { load_sym(lib, "dubu_xrt_open")? },
            close: unsafe { load_sym(lib, "dubu_xrt_close")? },
            group_id: unsafe { load_sym(lib, "dubu_xrt_group_id")? },
            bo_alloc: unsafe { load_sym(lib, "dubu_xrt_bo_alloc")? },
            bo_map: unsafe { load_sym(lib, "dubu_xrt_bo_map")? },
            bo_export: unsafe { load_sym(lib, "dubu_xrt_bo_export_dmabuf")? },
            bo_sync: unsafe { load_sym(lib, "dubu_xrt_bo_sync")? },
            bo_free: unsafe { load_sym(lib, "dubu_xrt_bo_free")? },
            run_gemm: unsafe { load_sym(lib, "dubu_xrt_run_gemm")? },
        })
    }
}

/// Persistent HIP mapping of an XDNA 2 XRT buffer object (`dma-buf` import preferred,
/// `hipHostRegister(MAPPED)` fallback, or coherent `hipHostMalloc(MAPPED | COHERENT)` staging
/// buffer when XRT `VM_PFNMAP` BOs reject direct import/registration). Freed or unregistered
/// only on BO resize or drop.
#[cfg(feature = "hip")]
struct MappedBo {
    dev_ptr: u64,
    mapped_bytes: usize,
    kind: super::MappedBoKind,
    ext_mem: dubu_kernels::kernels::hiprtc::ffi::HipExternalMemory,
    /// `HostRegister`: registered XRT BO host VA.
    /// `PinnedHipStage`: `hipHostMalloc`-allocated coherent pinned host staging VA.
    /// `DmaBuf`: null.
    host_ptr: *mut c_void,
    free_fn:
        Option<unsafe extern "C" fn(*mut c_void) -> dubu_kernels::kernels::hiprtc::ffi::HipError>,
    host_free_fn:
        Option<unsafe extern "C" fn(*mut c_void) -> dubu_kernels::kernels::hiprtc::ffi::HipError>,
    destroy_ext_fn: Option<
        unsafe extern "C" fn(
            dubu_kernels::kernels::hiprtc::ffi::HipExternalMemory,
        ) -> dubu_kernels::kernels::hiprtc::ffi::HipError,
    >,
    unreg_fn:
        Option<unsafe extern "C" fn(*mut c_void) -> dubu_kernels::kernels::hiprtc::ffi::HipError>,
}

#[cfg(feature = "hip")]
// SAFETY: Owned exclusively inside `XrtExecState` under `AmdXrtGemmExecutor`'s `Mutex`,
// and always dropped before releasing the backing XRT BO.
unsafe impl Send for MappedBo {}

#[cfg(feature = "hip")]
impl MappedBo {
    fn is_valid_for(&self, current_host_ptr: *const u8, needed_bytes: usize) -> bool {
        super::mapped_bo_is_valid_for(
            self.dev_ptr,
            self.mapped_bytes,
            self.kind,
            self.host_ptr as usize,
            current_host_ptr as usize,
            needed_bytes,
        )
    }

    fn stage_host_ptr(&self) -> Option<*mut u8> {
        if self.kind == super::MappedBoKind::PinnedHipStage && !self.host_ptr.is_null() {
            Some(self.host_ptr.cast::<u8>())
        } else {
            None
        }
    }

    fn log_once(flag: &AtomicBool, msg: impl FnOnce() -> String) {
        if !flag.swap(true, Ordering::Relaxed) {
            let text = msg();
            tracing::debug!(target: "dubu::npu::xdna2", "{text}");
            if npu_profile_enabled() {
                eprintln!("[dubu-npu-profile] xdna2 {text}");
            }
        }
    }

    fn try_map(
        api: &dubu_kernels::kernels::hiprtc::ffi::HipApi,
        fns: &XrtBridgeFns,
        bo: &BoSlot,
        bytes: usize,
    ) -> Option<Self> {
        use dubu_kernels::kernels::hiprtc::ffi;
        static LOG_EXPORT_FAIL: AtomicBool = AtomicBool::new(false);
        static LOG_IMPORT_FAIL: AtomicBool = AtomicBool::new(false);
        static LOG_EXT_MAP_FAIL: AtomicBool = AtomicBool::new(false);
        static LOG_REG_FAIL: AtomicBool = AtomicBool::new(false);
        static LOG_REG_DPTR_FAIL: AtomicBool = AtomicBool::new(false);
        static LOG_MALLOC_COH_FAIL: AtomicBool = AtomicBool::new(false);
        static LOG_MALLOC_FAIL: AtomicBool = AtomicBool::new(false);
        static LOG_MALLOC_DPTR_FAIL: AtomicBool = AtomicBool::new(false);

        if bo.handle.is_null() || bo.ptr.is_null() || bytes == 0 || bytes > bo.cap {
            return None;
        }
        if let (Some(import_fn), Some(map_fn), Some(destroy_fn)) = (
            api.hip_import_external_memory,
            api.hip_external_memory_get_mapped_buffer,
            api.hip_destroy_external_memory,
        ) {
            let fd = unsafe { (fns.bo_export)(bo.handle) };
            if fd >= 0 {
                let hdesc = ffi::HipExternalMemoryHandleDesc {
                    handle_type: ffi::HIP_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD,
                    fd,
                    size: bytes as u64,
                    flags: 0,
                };
                let mut ext: ffi::HipExternalMemory = std::ptr::null_mut();
                let rc = unsafe { import_fn(&raw mut ext, &raw const hdesc) };
                if rc == ffi::HIP_SUCCESS && !ext.is_null() {
                    let bdesc = ffi::HipExternalMemoryBufferDesc {
                        offset: 0,
                        size: bytes as u64,
                        flags: 0,
                    };
                    let mut dptr: *mut c_void = std::ptr::null_mut();
                    let rc2 = unsafe { map_fn(&raw mut dptr, ext, &raw const bdesc) };
                    if rc2 == ffi::HIP_SUCCESS && !dptr.is_null() {
                        return Some(Self {
                            dev_ptr: dptr as u64,
                            mapped_bytes: bytes,
                            kind: super::MappedBoKind::DmaBuf,
                            ext_mem: ext,
                            host_ptr: std::ptr::null_mut(),
                            free_fn: Some(api.hip_free),
                            host_free_fn: None,
                            destroy_ext_fn: Some(destroy_fn),
                            unreg_fn: None,
                        });
                    }
                    Self::log_once(&LOG_EXT_MAP_FAIL, || {
                        format!(
                            "hipExternalMemoryGetMappedBuffer(bytes={bytes}) failed: {}",
                            api.hip_err_str(rc2)
                        )
                    });
                    unsafe {
                        let _ = destroy_fn(ext);
                    }
                } else {
                    Self::log_once(&LOG_IMPORT_FAIL, || {
                        format!(
                            "hipImportExternalMemory(fd={fd}, bytes={bytes}) failed: {}",
                            api.hip_err_str(rc)
                        )
                    });
                    // `hipImportExternalMemory` takes ownership of `fd` only on success.
                    unsafe { libc::close(fd) };
                }
            } else {
                Self::log_once(&LOG_EXPORT_FAIL, || {
                    format!("dubu_xrt_bo_export_dmabuf(bytes={bytes}) failed: fd={fd}")
                });
            }
        }
        if let (Some(reg_fn), Some(get_dev_fn)) =
            (api.hip_host_register, api.hip_host_get_device_pointer)
        {
            let rc = unsafe { reg_fn(bo.ptr.cast(), bytes, ffi::HIP_HOST_REGISTER_MAPPED) };
            if rc == ffi::HIP_SUCCESS {
                let mut dptr: *mut c_void = std::ptr::null_mut();
                let rc2 = unsafe { get_dev_fn(&raw mut dptr, bo.ptr.cast(), 0) };
                if rc2 == ffi::HIP_SUCCESS && !dptr.is_null() {
                    return Some(Self {
                        dev_ptr: dptr as u64,
                        mapped_bytes: bytes,
                        kind: super::MappedBoKind::HostRegister,
                        ext_mem: std::ptr::null_mut(),
                        host_ptr: bo.ptr.cast(),
                        free_fn: None,
                        host_free_fn: None,
                        destroy_ext_fn: None,
                        unreg_fn: api.hip_host_unregister,
                    });
                }
                Self::log_once(&LOG_REG_DPTR_FAIL, || {
                    format!(
                        "hipHostGetDevicePointer(bo.ptr, bytes={bytes}) failed: {}",
                        api.hip_err_str(rc2)
                    )
                });
                if let Some(unreg_fn) = api.hip_host_unregister {
                    unsafe {
                        let _ = unreg_fn(bo.ptr.cast());
                    }
                }
            } else {
                Self::log_once(&LOG_REG_FAIL, || {
                    format!(
                        "hipHostRegister(bo.ptr, bytes={bytes}, MAPPED) failed: {}",
                        api.hip_err_str(rc)
                    )
                });
            }
        }
        if let (Some(malloc_fn), Some(get_dev_fn), Some(host_free_fn)) = (
            api.hip_host_malloc,
            api.hip_host_get_device_pointer,
            api.hip_host_free,
        ) {
            let mut hptr: *mut c_void = std::ptr::null_mut();
            let flags_coh = ffi::HIP_HOST_MALLOC_MAPPED | ffi::HIP_HOST_MALLOC_COHERENT;
            let mut rc = unsafe { malloc_fn(&raw mut hptr, bytes, flags_coh) };
            if rc != ffi::HIP_SUCCESS || hptr.is_null() {
                Self::log_once(&LOG_MALLOC_COH_FAIL, || {
                    format!(
                        "hipHostMalloc(bytes={bytes}, MAPPED|COHERENT) failed: {}; falling back to MAPPED",
                        api.hip_err_str(rc)
                    )
                });
                hptr = std::ptr::null_mut();
                rc = unsafe { malloc_fn(&raw mut hptr, bytes, ffi::HIP_HOST_MALLOC_MAPPED) };
            }
            if rc == ffi::HIP_SUCCESS && !hptr.is_null() {
                let mut dptr: *mut c_void = std::ptr::null_mut();
                let rc2 = unsafe { get_dev_fn(&raw mut dptr, hptr, 0) };
                if rc2 == ffi::HIP_SUCCESS && !dptr.is_null() {
                    return Some(Self {
                        dev_ptr: dptr as u64,
                        mapped_bytes: bytes,
                        kind: super::MappedBoKind::PinnedHipStage,
                        ext_mem: std::ptr::null_mut(),
                        host_ptr: hptr,
                        free_fn: None,
                        host_free_fn: Some(host_free_fn),
                        destroy_ext_fn: None,
                        unreg_fn: None,
                    });
                }
                Self::log_once(&LOG_MALLOC_DPTR_FAIL, || {
                    format!(
                        "hipHostGetDevicePointer(hipHostMalloc, bytes={bytes}) failed: {}",
                        api.hip_err_str(rc2)
                    )
                });
                unsafe {
                    let _ = host_free_fn(hptr);
                }
            } else {
                Self::log_once(&LOG_MALLOC_FAIL, || {
                    format!(
                        "hipHostMalloc(bytes={bytes}, MAPPED) failed: {}",
                        api.hip_err_str(rc)
                    )
                });
            }
        }
        None
    }
}

#[cfg(feature = "hip")]
impl Drop for MappedBo {
    fn drop(&mut self) {
        match self.kind {
            super::MappedBoKind::DmaBuf => {
                if self.dev_ptr != 0
                    && let Some(free_fn) = self.free_fn
                {
                    unsafe {
                        let _ = free_fn(self.dev_ptr as *mut c_void);
                    }
                    self.dev_ptr = 0;
                }
                if !self.ext_mem.is_null()
                    && let Some(destroy_fn) = self.destroy_ext_fn
                {
                    unsafe {
                        let _ = destroy_fn(self.ext_mem);
                    }
                    self.ext_mem = std::ptr::null_mut();
                }
            }
            super::MappedBoKind::HostRegister => {
                if !self.host_ptr.is_null()
                    && let Some(unreg_fn) = self.unreg_fn
                {
                    unsafe {
                        let _ = unreg_fn(self.host_ptr);
                    }
                    self.host_ptr = std::ptr::null_mut();
                }
            }
            super::MappedBoKind::PinnedHipStage => {
                if !self.host_ptr.is_null()
                    && let Some(host_free_fn) = self.host_free_fn
                {
                    unsafe {
                        let _ = host_free_fn(self.host_ptr);
                    }
                    self.host_ptr = std::ptr::null_mut();
                }
                self.dev_ptr = 0;
            }
        }
    }
}

/// Persistent 16-byte pinned/mapped buffer for GPU-side `bfp16ebs8` outlier counters.
/// Registered once with `hipHostRegister(MAPPED)` and zeroed before each pack launch.
#[cfg(feature = "hip")]
struct PersistentOutlierStats {
    buf: Box<[u32; 4]>,
    dev_ptr: u64,
    unreg_fn:
        Option<unsafe extern "C" fn(*mut c_void) -> dubu_kernels::kernels::hiprtc::ffi::HipError>,
}

#[cfg(feature = "hip")]
// SAFETY: Exclusively accessed under `AmdXrtGemmExecutor`'s `Mutex`; `Box<[u32; 4]>` heap
// address stays fixed across moves and is unregistered before drop.
unsafe impl Send for PersistentOutlierStats {}

#[cfg(feature = "hip")]
impl PersistentOutlierStats {
    fn try_new(api: &dubu_kernels::kernels::hiprtc::ffi::HipApi) -> Option<Self> {
        use dubu_kernels::kernels::hiprtc::ffi;
        let (reg_fn, get_dev_fn) = (api.hip_host_register?, api.hip_host_get_device_pointer?);
        let mut buf = Box::new([0u32; 4]);
        let host_ptr = buf.as_mut_ptr().cast::<c_void>();
        let bytes = core::mem::size_of::<[u32; 4]>();
        if unsafe { reg_fn(host_ptr, bytes, ffi::HIP_HOST_REGISTER_MAPPED) } != ffi::HIP_SUCCESS {
            return None;
        }
        let mut dptr: *mut c_void = std::ptr::null_mut();
        if unsafe { get_dev_fn(&raw mut dptr, host_ptr, 0) } != ffi::HIP_SUCCESS || dptr.is_null() {
            if let Some(unreg_fn) = api.hip_host_unregister {
                unsafe {
                    let _ = unreg_fn(host_ptr);
                }
            }
            return None;
        }
        Some(Self {
            buf,
            dev_ptr: dptr as u64,
            unreg_fn: api.hip_host_unregister,
        })
    }

    fn reset(&mut self) {
        let p = self.buf.as_mut_ptr();
        for i in 0..4 {
            unsafe { core::ptr::write_volatile(p.add(i), 0) };
        }
    }

    fn read(&self) -> [u32; 4] {
        let p = self.buf.as_ptr();
        unsafe {
            [
                core::ptr::read_volatile(p),
                core::ptr::read_volatile(p.add(1)),
                core::ptr::read_volatile(p.add(2)),
                core::ptr::read_volatile(p.add(3)),
            ]
        }
    }
}

#[cfg(feature = "hip")]
impl Drop for PersistentOutlierStats {
    fn drop(&mut self) {
        if let Some(unreg_fn) = self.unreg_fn {
            unsafe {
                let _ = unreg_fn(self.buf.as_mut_ptr().cast::<c_void>());
            }
        }
    }
}

struct BoSlot {
    handle: *mut c_void,
    ptr: *mut u8,
    cap: usize,
    #[cfg(feature = "hip")]
    mapped: Option<MappedBo>,
    #[cfg(feature = "hip")]
    map_failed_state: Option<(usize, u32)>,
}

impl BoSlot {
    const fn empty() -> Self {
        Self {
            handle: std::ptr::null_mut(),
            ptr: std::ptr::null_mut(),
            cap: 0,
            #[cfg(feature = "hip")]
            mapped: None,
            #[cfg(feature = "hip")]
            map_failed_state: None,
        }
    }

    fn clear(&mut self, fns: &XrtBridgeFns) {
        // Release HIP mapping/registration before freeing the backing XRT BO.
        #[cfg(feature = "hip")]
        {
            self.mapped = None;
            self.map_failed_state = None;
        }
        if !self.handle.is_null() {
            unsafe { (fns.bo_free)(self.handle) };
            self.handle = std::ptr::null_mut();
            self.ptr = std::ptr::null_mut();
            self.cap = 0;
        }
    }

    fn ensure(
        &mut self,
        fns: &XrtBridgeFns,
        ctx: *mut c_void,
        group_id: c_int,
        bytes: usize,
    ) -> Result<()> {
        if !self.handle.is_null() && self.cap >= bytes {
            return Ok(());
        }
        self.clear(fns);
        let h = unsafe { (fns.bo_alloc)(ctx, bytes, group_id) };
        if h.is_null() {
            return Err(NpuError::ExecutionFailed(format!(
                "dubu_xrt_bo_alloc({bytes} B, grp={group_id}) failed"
            )));
        }
        let p = unsafe { (fns.bo_map)(h) } as *mut u8;
        if p.is_null() {
            unsafe { (fns.bo_free)(h) };
            return Err(NpuError::ExecutionFailed(
                "dubu_xrt_bo_map returned null".into(),
            ));
        }
        self.handle = h;
        self.ptr = p;
        self.cap = bytes;
        Ok(())
    }

    #[cfg(feature = "hip")]
    fn ensure_hip_mapped(
        &mut self,
        api: &dubu_kernels::kernels::hiprtc::ffi::HipApi,
        fns: &XrtBridgeFns,
        needed_bytes: usize,
    ) -> Option<(u64, super::MappedBoKind, Option<*mut u8>)> {
        if let Some(m) = self.mapped.as_ref()
            && m.is_valid_for(self.ptr, needed_bytes)
        {
            return Some((m.dev_ptr, m.kind, m.stage_host_ptr()));
        }
        // Drop any undersized or stale mapping before re-mapping the full BO capacity.
        self.mapped = None;
        let map_bytes = self.cap.max(needed_bytes);
        if let Some((failed_bytes, skips)) = self.map_failed_state.as_mut()
            && *failed_bytes == map_bytes
            && *skips < 64
        {
            *skips += 1;
            return None;
        }
        let Some(m) = MappedBo::try_map(api, fns, self, map_bytes) else {
            self.map_failed_state = Some((map_bytes, 0));
            return None;
        };
        self.map_failed_state = None;
        let res = (m.dev_ptr, m.kind, m.stage_host_ptr());
        self.mapped = Some(m);
        Some(res)
    }
}

struct XrtExecState {
    fns: Arc<XrtBridgeFns>,
    ctx: *mut c_void,
    grp_y: c_int,
    grp_x: c_int,
    grp_w: c_int,
    bo_y: BoSlot,
    bo_x: BoSlot,
    bo_w: BoSlot,
    #[cfg(feature = "hip")]
    outlier_stats: Option<PersistentOutlierStats>,
    #[cfg(feature = "hip")]
    outlier_stats_init_attempted: bool,
    // Bounded LRU cache of pre-packed bfp16ebs8 weight BOs sized from `max_npu_ram_bytes`.
    w_cache: Vec<(u64, BoSlot)>,
    w_cache_bytes: usize,
    art_cache: crate::npu::ArtifactCache,
    art_cache_misses: std::collections::HashSet<u64>,
    // Cached instruction sequences keyed by (rounds, kc, nb, ldy).
    instr_cache: std::collections::HashMap<u64, Vec<u32>>,
}

impl XrtExecState {
    fn get_or_pack_weight_bo(
        &mut self,
        w_kn_f16: &[u16],
        cols: usize,
        rows: usize,
        k_pad: usize,
        n_pad: usize,
        w_bytes: usize,
        w_key: u64,
    ) -> Result<*mut c_void> {
        let fns = Arc::clone(&self.fns);
        let ctx = self.ctx;
        let grp_w = self.grp_w;
        const MAX_CACHE_ENTRIES: usize = 512;
        let max_cache_bytes = crate::npu::backend::max_npu_ram_bytes_hint();

        if let Some(pos) = self.w_cache.iter().position(|(k, _)| *k == w_key) {
            let entry = self.w_cache.remove(pos);
            let h = entry.1.handle;
            self.w_cache.push(entry);
            return Ok(h);
        }
        if w_bytes <= max_cache_bytes {
            while !self.w_cache.is_empty()
                && (self.w_cache.len() >= MAX_CACHE_ENTRIES
                    || self.w_cache_bytes + w_bytes > max_cache_bytes)
            {
                let (_, mut ev) = self.w_cache.remove(0);
                self.w_cache_bytes = self.w_cache_bytes.saturating_sub(ev.cap);
                ev.clear(&fns);
            }
            let mut slot = BoSlot::empty();
            slot.ensure(&fns, ctx, grp_w, w_bytes)?;
            let w_slice = unsafe { core::slice::from_raw_parts_mut(slot.ptr, w_bytes) };
            let art_key = AmdXrtGemmExecutor::packed_w_cache_key(w_key, k_pad, n_pad);
            let loaded_from_disk = if self.art_cache_misses.contains(&w_key) {
                false
            } else if let Ok(Some(hit)) = self.art_cache.get(&art_key)
                && hit.payload.len() == w_bytes
            {
                w_slice.copy_from_slice(&hit.payload);
                true
            } else {
                self.art_cache_misses.insert(w_key);
                false
            };
            if !loaded_from_disk {
                pack_w_bfp16_from_kn_f16(w_slice, w_kn_f16, cols, rows, k_pad, n_pad);
                // Avoid synchronous disk `put` (`sync_all` + dir scan) under the executor mutex
                // on large hot prefill matrices; keep disk persistence only for small <= 16 MiB weights.
                if w_bytes <= 16 * 1024 * 1024 {
                    let _ = self.art_cache.put(&crate::npu::CompiledArtifact {
                        key: art_key,
                        payload: w_slice.to_vec(),
                    });
                    self.art_cache_misses.remove(&w_key);
                }
            }
            let rc_w = unsafe { (fns.bo_sync)(slot.handle, 1) };
            if rc_w != 0 {
                slot.clear(&fns);
                return Err(NpuError::ExecutionFailed(format!(
                    "XDNA2 W sync_to_device failed ({rc_w})"
                )));
            }
            let h = slot.handle;
            self.w_cache_bytes += slot.cap;
            self.w_cache.push((w_key, slot));
            return Ok(h);
        }
        self.bo_w.ensure(&fns, ctx, grp_w, w_bytes)?;
        let w_slice = unsafe { core::slice::from_raw_parts_mut(self.bo_w.ptr, w_bytes) };
        pack_w_bfp16_from_kn_f16(w_slice, w_kn_f16, cols, rows, k_pad, n_pad);
        let rc_w = unsafe { (fns.bo_sync)(self.bo_w.handle, 1) };
        if rc_w != 0 {
            return Err(NpuError::ExecutionFailed(format!(
                "XDNA2 W sync_to_device failed ({rc_w})"
            )));
        }
        Ok(self.bo_w.handle)
    }
}

// SAFETY: Protected exclusively by Mutex inside AmdXrtGemmExecutor.
unsafe impl Send for XrtExecState {}

impl Drop for XrtExecState {
    fn drop(&mut self) {
        #[cfg(feature = "hip")]
        {
            self.outlier_stats = None;
        }
        for (_, slot) in &mut self.w_cache {
            slot.clear(&self.fns);
        }
        for slot in [&mut self.bo_y, &mut self.bo_x, &mut self.bo_w] {
            slot.clear(&self.fns);
        }
        if !self.ctx.is_null() {
            unsafe { (self.fns.close)(self.ctx) };
            self.ctx = std::ptr::null_mut();
        }
    }
}
