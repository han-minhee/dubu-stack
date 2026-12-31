use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use super::ffi::{self, HIP_HOST_REGISTER_MAPPED, HIP_SUCCESS, HipApi, HipDevicePtr};

struct RegisteredMrEntry {
    owner: Option<Weak<dyn crate::dist::CommBackend>>,
    explicit_unreg: bool,
    unreg_fn: Option<unsafe extern "C" fn(host_ptr: *mut c_void) -> ffi::HipError>,
    send_hptr: usize,
    send_len: usize,
    recv_hptr: usize,
    recv_len: usize,
    send_dptr: Option<HipDevicePtr>,
    recv_dptr: Option<HipDevicePtr>,
}

// SAFETY: Device pointers derived from `hipHostRegister` are process-global valid pointers
// while `owner` (or the owning `Usb4Inner` before explicit `unregister_rdma_mr`) keeps the
// backing `memfd` mappings alive.
unsafe impl Send for RegisteredMrEntry {}

fn rdma_mr_cache() -> &'static Mutex<Vec<RegisteredMrEntry>> {
    static CACHE: OnceLock<Mutex<Vec<RegisteredMrEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

/// Explicitly unregister cached `hipHostRegister` RDMA MR mappings before `memfd` unmap.
#[cfg_attr(not(feature = "usb4-rdma"), allow(dead_code))]
pub(crate) fn unregister_rdma_mr(
    send_hptr: usize,
    send_len: usize,
    recv_hptr: usize,
    recv_len: usize,
) {
    let mut entries = rdma_mr_cache().lock().unwrap_or_else(|e| e.into_inner());
    let mut i = 0;
    while i < entries.len() {
        let e = &entries[i];
        if e.send_hptr == send_hptr
            && e.send_len == send_len
            && e.recv_hptr == recv_hptr
            && e.recv_len == recv_len
        {
            let removed = entries.swap_remove(i);
            if let Some(unreg) = removed.unreg_fn {
                if removed.send_dptr.is_some() {
                    let _ = unsafe { unreg(removed.send_hptr as *mut c_void) };
                }
                if removed.recv_dptr.is_some() {
                    let _ = unsafe { unreg(removed.recv_hptr as *mut c_void) };
                }
            }
        } else {
            i += 1;
        }
    }
}

const MAX_RDMA_NEGATIVE_CACHE: usize = 64;

fn get_or_register_rdma_mrs_inner(
    api: &HipApi,
    owner: Option<Weak<dyn crate::dist::CommBackend>>,
    explicit_unreg: bool,
    send_hptr: *mut u8,
    send_len: usize,
    recv_hptr: *const u8,
    recv_len: usize,
) -> Option<(HipDevicePtr, HipDevicePtr)> {
    if std::env::var_os("DUBU_DEV_NO_UMA_RDMA_REG").is_some() {
        return None;
    }
    let (Some(reg), Some(get_dptr)) = (api.hip_host_register, api.hip_host_get_device_pointer)
    else {
        return None;
    };
    let mut entries = rdma_mr_cache().lock().unwrap_or_else(|e| e.into_inner());

    // Prune and unregister any entries whose CommBackend has been dropped.
    entries.retain(|e| {
        if !e.explicit_unreg && e.owner.as_ref().is_none_or(|w| w.strong_count() == 0) {
            if let Some(unreg) = e.unreg_fn.or(api.hip_host_unregister) {
                if e.send_dptr.is_some() {
                    let _ = unsafe { unreg(e.send_hptr as *mut c_void) };
                }
                if e.recv_dptr.is_some() {
                    let _ = unsafe { unreg(e.recv_hptr as *mut c_void) };
                }
            }
            false
        } else {
            true
        }
    });

    let sk = send_hptr as usize;
    let rk = recv_hptr as usize;
    if let Some(e) = entries.iter().find(|e| {
        e.send_hptr == sk && e.send_len == send_len && e.recv_hptr == rk && e.recv_len == recv_len
    }) {
        return match (e.send_dptr, e.recv_dptr) {
            (Some(s), Some(r)) => Some((s, r)),
            _ => None,
        };
    }

    let reg_one = |ptr: *mut c_void, len: usize| -> Option<HipDevicePtr> {
        let rc = unsafe { reg(ptr, len, HIP_HOST_REGISTER_MAPPED) };
        if rc != HIP_SUCCESS {
            tracing::debug!("hipHostRegister({len}) failed ({rc}); using async copy fallback");
            return None;
        }
        let mut dptr: HipDevicePtr = std::ptr::null_mut();
        let grc = unsafe { get_dptr(&mut dptr, ptr, 0) };
        if grc != HIP_SUCCESS || dptr.is_null() {
            if let Some(unreg) = api.hip_host_unregister {
                let _ = unsafe { unreg(ptr) };
            }
            tracing::debug!("hipHostGetDevicePointer({len}) failed ({grc}); using fallback");
            return None;
        }
        Some(dptr)
    };

    let send_dptr = reg_one(send_hptr.cast::<c_void>(), send_len);
    let recv_dptr = if send_dptr.is_some() {
        reg_one(recv_hptr as *mut c_void, recv_len)
    } else {
        None
    };
    if send_dptr.is_some()
        && recv_dptr.is_none()
        && let Some(unreg) = api.hip_host_unregister
    {
        let _ = unsafe { unreg(send_hptr.cast::<c_void>()) };
    }
    match (send_dptr, recv_dptr) {
        (Some(s), Some(r)) => {
            tracing::info!(
                "hiprtc zero-copy UMA RDMA MRs registered (send={send_len}B, recv={recv_len}B)"
            );
            entries.push(RegisteredMrEntry {
                owner,
                explicit_unreg,
                unreg_fn: api.hip_host_unregister,
                send_hptr: sk,
                send_len,
                recv_hptr: rk,
                recv_len,
                send_dptr: Some(s),
                recv_dptr: Some(r),
            });
            Some((s, r))
        }
        _ => {
            // Cache failed registrations (bounded) so hot collectives do not retry
            // `hipHostRegister` syscalls on every step when pinning is unavailable.
            let neg_count = entries.iter().filter(|e| e.send_dptr.is_none()).count();
            if neg_count >= MAX_RDMA_NEGATIVE_CACHE
                && let Some(pos) = entries.iter().position(|e| e.send_dptr.is_none())
            {
                entries.remove(pos);
            }
            entries.push(RegisteredMrEntry {
                owner,
                explicit_unreg,
                unreg_fn: None,
                send_hptr: sk,
                send_len,
                recv_hptr: rk,
                recv_len,
                send_dptr: None,
                recv_dptr: None,
            });
            None
        }
    }
}

pub(super) fn get_or_register_rdma_mrs(
    api: &HipApi,
    comm: &Arc<dyn crate::dist::CommBackend>,
    send_hptr: *mut u8,
    send_len: usize,
    recv_hptr: *const u8,
    recv_len: usize,
) -> Option<(HipDevicePtr, HipDevicePtr)> {
    get_or_register_rdma_mrs_inner(
        api,
        Some(Arc::downgrade(comm)),
        false,
        send_hptr,
        send_len,
        recv_hptr,
        recv_len,
    )
}

#[cfg(feature = "usb4-rdma")]
pub(super) fn get_or_register_rdma_mrs_explicit(
    api: &HipApi,
    send_hptr: *mut u8,
    send_len: usize,
    recv_hptr: *const u8,
    recv_len: usize,
) -> Option<(HipDevicePtr, HipDevicePtr)> {
    get_or_register_rdma_mrs_inner(api, None, true, send_hptr, send_len, recv_hptr, recv_len)
}
