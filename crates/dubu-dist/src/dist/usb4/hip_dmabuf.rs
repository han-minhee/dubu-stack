//! ROCm/HSA coherent DMA-BUF ring bridge (`W3-2b`) for zero-copy GPU <-> USB4-RDMA staging.

#[cfg(all(feature = "hip", target_os = "linux"))]
use super::ar_ring::{AR_RING_MAILBOX_BYTES, validate_ar_ring_len};
use super::ar_ring::{CoherentArRing, CoherentArRingFactory};
#[cfg(all(feature = "hip", target_os = "linux"))]
use std::os::fd::{FromRawFd, OwnedFd};
#[cfg(all(feature = "hip", target_os = "linux"))]
use std::sync::OnceLock;

#[cfg(all(feature = "hip", target_os = "linux"))]
type HsaExportDmabufFn =
    unsafe extern "C" fn(*const std::ffi::c_void, usize, *mut i32, *mut u64) -> i32;

#[cfg(all(feature = "hip", target_os = "linux"))]
fn hsa_export_symbol() -> Option<HsaExportDmabufFn> {
    static SYM: OnceLock<Option<HsaExportDmabufFn>> = OnceLock::new();
    *SYM.get_or_init(|| {
        let mut handle: *mut std::ffi::c_void = std::ptr::null_mut();
        for name in [
            "libhsa-runtime64.so.1",
            "libhsa-runtime64.so",
            "/opt/rocm/lib/libhsa-runtime64.so.1",
            "/opt/rocm/lib/libhsa-runtime64.so",
        ] {
            let Ok(c_name) = std::ffi::CString::new(name) else {
                continue;
            };
            // SAFETY: candidate library names are NUL-terminated and `dlopen` returns
            // either a process-global handle or null.
            let candidate =
                unsafe { libc::dlopen(c_name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if !candidate.is_null() {
                handle = candidate;
                break;
            }
        }
        if handle.is_null() {
            return None;
        }
        let sym_name = std::ffi::CString::new("hsa_amd_portable_export_dmabuf").ok()?;
        // SAFETY: `handle` is a live dlopen handle and `sym_name` is NUL-terminated.
        let sym = unsafe { libc::dlsym(handle, sym_name.as_ptr()) };
        if sym.is_null() {
            return None;
        }
        // SAFETY: `hsa_amd_portable_export_dmabuf` has the exact ROCm HSA ABI signature
        // `hsa_status_t(const void*, size_t, int*, uint64_t*)`.
        Some(unsafe { std::mem::transmute_copy(&sym) })
    })
}

#[cfg(all(feature = "hip", target_os = "linux"))]
fn try_hsa_export_dmabuf(ptr: *const u8, len: usize) -> std::result::Result<OwnedFd, String> {
    let Some(export_fn) = hsa_export_symbol() else {
        return Err(
            "hsa_amd_portable_export_dmabuf unavailable in libhsa-runtime64; driver does not expose DMA-BUF export"
                .to_owned(),
        );
    };
    let mut fd: i32 = -1;
    let mut offset: u64 = 0;
    // SAFETY: `ptr` is the live coherent ring base and `fd`/`offset` are valid
    // out-pointers for the ROCm HSA portable DMA-BUF export API.
    let status = unsafe { export_fn(ptr.cast(), len, &mut fd, &mut offset) };
    if status != 0 || fd < 0 {
        return Err(format!(
            "hsa_amd_portable_export_dmabuf(status={status}, fd={fd}) failed; driver does not export a DMA-BUF FD"
        ));
    }
    if offset != 0 {
        // SAFETY: `fd` was just opened by `hsa_amd_portable_export_dmabuf` and is unowned here.
        let _ = unsafe { libc::close(fd) };
        return Err(format!(
            "hsa_amd_portable_export_dmabuf returned non-zero offset {offset}; whole-ring MR registration unsupported"
        ));
    }
    // SAFETY: `fd` was just created by the export call and is uniquely owned here.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// HIP coherent/mapped host AR staging ring used by the live TP2 `W3-2b` path.
#[cfg(all(feature = "hip", target_os = "linux"))]
struct HipCoherentArRing {
    host_ptr: *mut u8,
    dev_ptr: dubu_kernels::kernels::hiprtc::ffi::HipDevicePtr,
    len: usize,
    free_fn:
        unsafe extern "C" fn(*mut std::ffi::c_void) -> dubu_kernels::kernels::hiprtc::ffi::HipError,
}

// SAFETY: the ring uniquely owns its coherent host mapping and derived device pointer;
// callers synchronize all GPU/RDMA operations before dropping it.
#[cfg(all(feature = "hip", target_os = "linux"))]
unsafe impl Send for HipCoherentArRing {}

#[cfg(all(feature = "hip", target_os = "linux"))]
impl std::fmt::Debug for HipCoherentArRing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipCoherentArRing")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

#[cfg(all(feature = "hip", target_os = "linux"))]
impl HipCoherentArRing {
    fn new(size: usize) -> std::result::Result<Self, String> {
        use dubu_kernels::kernels::hiprtc::ffi::{
            HIP_HOST_MALLOC_COHERENT, HIP_HOST_MALLOC_MAPPED, HIP_SUCCESS,
        };
        validate_ar_ring_len(size).map_err(|err| err.to_string())?;
        let api = dubu_kernels::kernels::hiprtc::ffi::get_api()
            .ok_or_else(|| "HIP runtime API unavailable for coherent AR ring".to_owned())?;
        let Some(malloc) = api.hip_host_malloc else {
            return Err("hipHostMalloc unavailable".to_owned());
        };
        let Some(free) = api.hip_host_free else {
            return Err("hipHostFree unavailable".to_owned());
        };
        let Some(get_dptr) = api.hip_host_get_device_pointer else {
            return Err("hipHostGetDevicePointer unavailable".to_owned());
        };
        let flags = HIP_HOST_MALLOC_COHERENT | HIP_HOST_MALLOC_MAPPED;
        let mut host_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: `host_ptr` is a valid out-pointer and `size` was cap-validated above.
        let rc = unsafe { malloc(&mut host_ptr, size, flags) };
        if rc != HIP_SUCCESS || host_ptr.is_null() {
            return Err(format!(
                "hipHostMalloc(coherent, {size} B) failed: {}",
                api.hip_err_str(rc)
            ));
        }
        let mut dev_ptr: dubu_kernels::kernels::hiprtc::ffi::HipDevicePtr = std::ptr::null_mut();
        // SAFETY: `host_ptr` came from hipHostMalloc and `dev_ptr` is a valid out-pointer.
        let grc = unsafe { get_dptr(&mut dev_ptr, host_ptr, 0) };
        if grc != HIP_SUCCESS || dev_ptr.is_null() {
            // SAFETY: `host_ptr` is owned here and not yet wrapped/returned.
            let _ = unsafe { free(host_ptr) };
            return Err(format!(
                "hipHostGetDevicePointer({size} B) failed: {}",
                api.hip_err_str(grc)
            ));
        }
        // SAFETY: `host_ptr` is a freshly allocated uniquely owned `size`-byte mapping.
        unsafe { std::ptr::write_bytes(host_ptr.cast::<u8>(), 0, size) };
        Ok(Self {
            host_ptr: host_ptr.cast::<u8>(),
            dev_ptr,
            len: size,
            free_fn: free,
        })
    }
}

#[cfg(all(feature = "hip", target_os = "linux"))]
impl CoherentArRing for HipCoherentArRing {
    fn len(&self) -> usize {
        self.len
    }

    fn host_ptr(&self) -> *const u8 {
        self.host_ptr.cast_const()
    }

    fn payload_offset(&self) -> usize {
        AR_RING_MAILBOX_BYTES.min(self.len)
    }

    fn device_ptr(&self) -> Option<*mut std::ffi::c_void> {
        Some(self.dev_ptr)
    }

    fn try_export_dmabuf(&self) -> std::result::Result<OwnedFd, String> {
        try_hsa_export_dmabuf(self.host_ptr.cast_const(), self.len)
    }
}

#[cfg(all(feature = "hip", target_os = "linux"))]
impl Drop for HipCoherentArRing {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            // SAFETY: `host_ptr` was returned by hipHostMalloc and is freed exactly once here.
            let _ = unsafe { (self.free_fn)(self.host_ptr.cast()) };
            self.host_ptr = std::ptr::null_mut();
        }
    }
}

/// Production coherent ring factory; on non-HIP builds it fails closed with an explicit
/// reason so the FD/shared fallback chain stays observable and logged.
pub(super) struct DefaultCoherentArRingFactory;

impl CoherentArRingFactory for DefaultCoherentArRingFactory {
    fn create(&self, len: usize) -> std::result::Result<Box<dyn CoherentArRing>, String> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            HipCoherentArRing::new(len).map(|ring| Box::new(ring) as Box<dyn CoherentArRing>)
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            let _ = len;
            Err("HIP feature disabled; coherent AR staging ring requires `hip` on Linux".to_owned())
        }
    }
}
