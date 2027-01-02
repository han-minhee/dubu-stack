use super::ar_ring::{
    AR_RING_MAILBOX_BYTES, ArMrAllocation, ArMrRegistrar, ArRingMode, CoherentArRing,
    CoherentArRingFactory, CoherentHostRingSlot, MAX_COHERENT_AR_RING_BYTES, MR_TEARDOWN_ORDER,
    MrTeardownPhase, alloc_ar_mr_with_coherent_ring, alloc_ar_mr_with_fallback,
    cleanup_mr_registrations, create_memfd_for_mr,
};
use super::configfs::inspect_usb4_busy_poll_at;
use super::poll::{
    BackoffAction, DEFAULT_IDLE_SLEEP_US, DEFAULT_SPIN_US, MAX_IDLE_SLEEP_US, MAX_SPIN_US,
    STANDING_IMM_RECVS, STANDING_IMM_REFILL_AT, decrement_posted_imm_recv, escalating_backoff,
    is_send_opcode, parse_micros, resolve_standing_imm_watermarks, validate_slot_capacity,
};
use super::{MrKey, Usb4Comm, Usb4Inner, fast_mr_registry};
use crate::dist::{DistError, WireDType, peer_slot_layout, wire_elem_bytes};
use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;
use usb4_rdma_core::{AccessFlags, WcOpcode};

#[test]
fn mr_key_registry_prunes_dead_entries() {
    let key = MrKey {
        send_hptr: 0x1000_0000,
        send_len: 4096,
        recv_hptr: 0x2000_0000,
        recv_len: 4096,
    };
    let dead: Weak<Usb4Inner> = Weak::new();
    {
        let mut reg = fast_mr_registry().lock().unwrap();
        reg.insert(key, dead);
        reg.retain(|_, w| w.strong_count() > 0);
        assert!(!reg.contains_key(&key));
    }
    assert!(
        Usb4Comm::lookup_fast_handle((
            key.send_hptr as *mut u8,
            key.send_len,
            key.recv_hptr as *const u8,
            key.recv_len,
        ))
        .is_none()
    );
}

#[test]
fn standing_imm_recv_watermarks_leave_headroom() {
    const {
        assert!(STANDING_IMM_RECVS >= 4);
        assert!(STANDING_IMM_REFILL_AT >= 1);
        assert!(STANDING_IMM_REFILL_AT < STANDING_IMM_RECVS);
    }
    let (recvs, refill_at) = resolve_standing_imm_watermarks();
    assert!((2..=64).contains(&recvs));
    assert!(refill_at >= 1 && refill_at < recvs);
}

#[test]
fn shared_cq_opcode_classification_splits_send_and_recv() {
    assert!(is_send_opcode(WcOpcode::Send));
    assert!(is_send_opcode(WcOpcode::RdmaWrite));
    assert!(is_send_opcode(WcOpcode::RdmaRead));
    assert!(!is_send_opcode(WcOpcode::Recv));
    assert!(!is_send_opcode(WcOpcode::RecvRdmaWithImm));
}

#[test]
fn usb4_slot_capacity_guard_rejects_zero_and_sub_element_slots() {
    assert_eq!(peer_slot_layout(0, 0, 2), (0, 0));
    assert!(matches!(
        validate_slot_capacity(0, wire_elem_bytes(WireDType::Bf16), "all_reduce_sum_f32"),
        Err(DistError::InvalidArg(_))
    ));
    assert_eq!(peer_slot_layout(8, 8, 8).1, 0);
    assert!(matches!(
        validate_slot_capacity(0, 8, "all_reduce_argmax"),
        Err(DistError::InvalidArg(_))
    ));
    assert!(validate_slot_capacity(8, 8, "all_reduce_argmax").is_ok());
    assert!(validate_slot_capacity(4, 2, "all_reduce_sum_f32").is_ok());
}

#[test]
fn imm_recv_counter_rejects_underflow_without_wrapping() {
    let counter = AtomicU32::new(0);
    assert!(matches!(
        decrement_posted_imm_recv(&counter),
        Err(DistError::Protocol(_))
    ));
    assert_eq!(counter.load(Ordering::Relaxed), 0);

    counter.store(2, Ordering::Relaxed);
    assert_eq!(decrement_posted_imm_recv(&counter).unwrap(), 1);
    assert_eq!(counter.load(Ordering::Relaxed), 1);
    assert_eq!(decrement_posted_imm_recv(&counter).unwrap(), 0);
    assert_eq!(counter.load(Ordering::Relaxed), 0);
    assert!(matches!(
        decrement_posted_imm_recv(&counter),
        Err(DistError::Protocol(_))
    ));
    assert_eq!(counter.load(Ordering::Relaxed), 0);
}

#[test]
fn poll_backoff_defaults_escalate_and_cap() {
    assert_eq!(parse_micros(None, DEFAULT_SPIN_US, 0, MAX_SPIN_US), 2_000);
    assert_eq!(
        parse_micros(Some("250"), DEFAULT_SPIN_US, 0, MAX_SPIN_US),
        250
    );
    assert_eq!(
        parse_micros(Some("bad"), DEFAULT_SPIN_US, 0, MAX_SPIN_US),
        2_000
    );
    assert_eq!(
        parse_micros(Some("999999"), DEFAULT_SPIN_US, 0, MAX_SPIN_US),
        MAX_SPIN_US
    );
    assert_eq!(
        parse_micros(None, DEFAULT_IDLE_SLEEP_US, 50, MAX_IDLE_SLEEP_US),
        500
    );

    let budget = Duration::from_micros(DEFAULT_SPIN_US);
    assert_eq!(
        escalating_backoff(Duration::from_micros(1_999), budget),
        BackoffAction::Spin
    );
    assert_eq!(
        escalating_backoff(Duration::from_micros(2_000), budget),
        BackoffAction::Yield
    );
    assert_eq!(
        escalating_backoff(Duration::from_micros(2_050), budget),
        BackoffAction::Sleep(Duration::from_micros(50))
    );
    assert_eq!(
        escalating_backoff(Duration::from_millis(4), budget),
        BackoffAction::Sleep(Duration::from_micros(200))
    );
    assert_eq!(
        escalating_backoff(Duration::from_millis(10), budget),
        BackoffAction::Sleep(Duration::from_micros(500))
    );
    assert_eq!(
        escalating_backoff(Duration::from_secs(1), budget),
        BackoffAction::Sleep(Duration::from_micros(500))
    );
}

#[test]
fn configfs_busy_poll_guidance_detects_untuned_and_tuned_endpoints() {
    let base = std::env::temp_dir().join(format!(
        "dubu-usb4-cfgfs-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let missing = inspect_usb4_busy_poll_at(&base);
    assert!(!missing.configfs_present);
    assert!(!missing.all_tuned());
    assert!(missing.guidance[0].contains("busy-poll"));

    let ep = base.join("0-1.1").join("u4rd0");
    std::fs::create_dir_all(&ep).unwrap();
    std::fs::write(ep.join("index"), "0\n").unwrap();
    std::fs::write(ep.join("busy_poll"), "0\n").unwrap();
    std::fs::write(ep.join("throttling"), "1000\n").unwrap();
    std::fs::write(ep.join("ring_size"), "64\n").unwrap();

    let untuned = inspect_usb4_busy_poll_at(&base);
    assert!(untuned.configfs_present);
    assert!(!untuned.all_tuned());
    assert_eq!(untuned.endpoints.len(), 1);
    assert_eq!(untuned.guidance.len(), 3);
    assert!(untuned.guidance.iter().any(|g| g.contains("busy_poll=0")));
    assert!(
        untuned
            .guidance
            .iter()
            .any(|g| g.contains("throttling=1000"))
    );
    assert!(untuned.guidance.iter().any(|g| g.contains("ring_size=64")));

    std::fs::write(ep.join("busy_poll"), "1\n").unwrap();
    std::fs::write(ep.join("throttling"), "0\n").unwrap();
    std::fs::write(ep.join("ring_size"), "256\n").unwrap();
    let tuned = inspect_usb4_busy_poll_at(&base);
    assert!(tuned.all_tuned());
    assert!(tuned.guidance.is_empty());

    let _ = std::fs::remove_dir_all(&base);
}

#[derive(Debug)]
struct MockMr(&'static str);

struct MockRegistrar {
    dmabuf_ok: bool,
    fd_ok: bool,
    alloc_ok: bool,
    local_ok: bool,
    fail_fd_creation: bool,
    calls: std::cell::RefCell<Vec<&'static str>>,
}

impl MockRegistrar {
    fn new(dmabuf_ok: bool, fd_ok: bool, alloc_ok: bool) -> Self {
        Self {
            dmabuf_ok,
            fd_ok,
            alloc_ok,
            local_ok: true,
            fail_fd_creation: false,
            calls: std::cell::RefCell::new(Vec::new()),
        }
    }

    fn with_local_ok(mut self, local_ok: bool) -> Self {
        self.local_ok = local_ok;
        self
    }
}

impl ArMrRegistrar for MockRegistrar {
    type Mr = MockMr;
    type LocalMr = MockMr;

    fn register_dmabuf(
        &self,
        _fd: OwnedFd,
        _len: usize,
        _access: AccessFlags,
    ) -> usb4_rdma_core::Result<Self::Mr> {
        self.calls.borrow_mut().push("dmabuf");
        if self.dmabuf_ok {
            Ok(MockMr("dmabuf"))
        } else {
            Err(usb4_rdma_core::Error::InvalidArg("mock dmabuf failure"))
        }
    }

    fn register_fd(
        &self,
        _fd: OwnedFd,
        _len: usize,
        _access: AccessFlags,
    ) -> usb4_rdma_core::Result<Self::Mr> {
        self.calls.borrow_mut().push("fd");
        if self.fd_ok {
            Ok(MockMr("fd"))
        } else {
            Err(usb4_rdma_core::Error::InvalidArg("mock fd failure"))
        }
    }

    fn allocate(&self, _len: usize, _access: AccessFlags) -> usb4_rdma_core::Result<Self::Mr> {
        self.calls.borrow_mut().push("alloc");
        if self.alloc_ok {
            Ok(MockMr("alloc"))
        } else {
            Err(usb4_rdma_core::Error::Exhausted)
        }
    }

    fn register_local(
        &self,
        _ptr: *mut u8,
        _len: usize,
        _access: AccessFlags,
    ) -> usb4_rdma_core::Result<Self::LocalMr> {
        self.calls.borrow_mut().push("local");
        if self.local_ok {
            Ok(MockMr("local"))
        } else {
            Err(usb4_rdma_core::Error::InvalidArg(
                "mock local register failure",
            ))
        }
    }

    fn create_backing_fd(&self, len: usize) -> std::result::Result<OwnedFd, String> {
        self.calls.borrow_mut().push("memfd");
        if self.fail_fd_creation {
            Err("mock memfd failure".into())
        } else {
            create_memfd_for_mr(len, "dubu-test-ar-ring")
        }
    }
}

fn test_access() -> AccessFlags {
    AccessFlags::LOCAL_READ | AccessFlags::LOCAL_WRITE | AccessFlags::REMOTE_READ
}

#[test]
fn alloc_ar_mr_rejects_zero_and_over_cap_before_allocation() {
    let backend = MockRegistrar::new(true, true, true);
    let zero = alloc_ar_mr_with_fallback(&backend, 0, test_access(), None).unwrap_err();
    assert!(matches!(zero, DistError::InvalidArg(_)));
    let over = alloc_ar_mr_with_fallback(
        &backend,
        MAX_COHERENT_AR_RING_BYTES + 1,
        test_access(),
        None,
    )
    .unwrap_err();
    assert!(matches!(over, DistError::InvalidArg(_)));
    assert!(over.to_string().contains("2 MiB"));
    assert!(backend.calls.borrow().is_empty());
    let cap = alloc_ar_mr_with_fallback(&backend, MAX_COHERENT_AR_RING_BYTES, test_access(), None)
        .unwrap();
    assert_eq!(cap.len, MAX_COHERENT_AR_RING_BYTES);
    assert_eq!(cap.mr.0, "fd");
}

#[test]
fn alloc_ar_mr_rejects_oversized_or_short_backing_fds() {
    let backend = MockRegistrar::new(true, true, true);
    let oversized =
        create_memfd_for_mr(MAX_COHERENT_AR_RING_BYTES + 4096, "test-oversized-dmabuf").unwrap();
    let alloc = alloc_ar_mr_with_fallback(&backend, 4096, test_access(), Some(oversized)).unwrap();
    assert_eq!(alloc.mode, ArRingMode::ExternalFd);
    let reason = alloc.fallback_reason.expect("fallback reason recorded");
    assert!(reason.contains("exceeds coherent AR MR cap"));
    assert!(!backend.calls.borrow().contains(&"dmabuf"));
    assert_eq!(*backend.calls.borrow(), vec!["memfd", "fd"]);

    let backend = MockRegistrar::new(true, true, true);
    let short = create_memfd_for_mr(1024, "test-short-dmabuf").unwrap();
    let alloc = alloc_ar_mr_with_fallback(&backend, 4096, test_access(), Some(short)).unwrap();
    assert_eq!(alloc.mode, ArRingMode::ExternalFd);
    let reason = alloc.fallback_reason.expect("fallback reason recorded");
    assert!(reason.contains("smaller than requested"));
    assert!(!backend.calls.borrow().contains(&"dmabuf"));
}

#[test]
fn alloc_ar_mr_fallback_chain_telemetry_labels() {
    let backend = MockRegistrar::new(true, true, true);
    let dmabuf = create_memfd_for_mr(4096, "test-dmabuf").unwrap();
    let alloc = alloc_ar_mr_with_fallback(&backend, 4096, test_access(), Some(dmabuf)).unwrap();
    assert_eq!(alloc.mode, ArRingMode::ExternalDmaBuf);
    assert_eq!(alloc.mode.as_str(), "external-dmabuf");
    assert_eq!(alloc.mr.0, "dmabuf");
    assert!(alloc.fallback_reason.is_none());
    assert_eq!(*backend.calls.borrow(), vec!["dmabuf"]);

    let backend = MockRegistrar::new(true, true, true);
    let alloc = alloc_ar_mr_with_fallback(&backend, 4096, test_access(), None).unwrap();
    assert_eq!(alloc.mode, ArRingMode::ExternalFd);
    assert_eq!(alloc.mode.as_str(), "external-fd");
    assert_eq!(alloc.mr.0, "fd");
    assert!(
        alloc
            .fallback_reason
            .unwrap()
            .contains("no external DMA-BUF OwnedFd")
    );
    assert_eq!(*backend.calls.borrow(), vec!["memfd", "fd"]);

    let backend = MockRegistrar::new(false, true, true);
    let dmabuf = create_memfd_for_mr(4096, "test-dmabuf").unwrap();
    let alloc = alloc_ar_mr_with_fallback(&backend, 4096, test_access(), Some(dmabuf)).unwrap();
    assert_eq!(alloc.mode, ArRingMode::ExternalFd);
    assert!(
        alloc
            .fallback_reason
            .unwrap()
            .contains("reg_mr_dmabuf failed")
    );
    assert_eq!(*backend.calls.borrow(), vec!["dmabuf", "memfd", "fd"]);

    let backend = MockRegistrar::new(false, false, true);
    let dmabuf = create_memfd_for_mr(4096, "test-dmabuf").unwrap();
    let alloc = alloc_ar_mr_with_fallback(&backend, 4096, test_access(), Some(dmabuf)).unwrap();
    assert_eq!(alloc.mode, ArRingMode::StandardAlloc);
    assert_eq!(alloc.mode.as_str(), "standard-alloc");
    let reason = alloc.fallback_reason.unwrap();
    assert!(reason.contains("reg_mr_dmabuf failed"));
    assert!(reason.contains("reg_mr_fd failed"));
    assert_eq!(
        *backend.calls.borrow(),
        vec!["dmabuf", "memfd", "fd", "alloc"]
    );

    let mut backend = MockRegistrar::new(false, false, true);
    backend.fail_fd_creation = true;
    let alloc = alloc_ar_mr_with_fallback(&backend, 4096, test_access(), None).unwrap();
    assert_eq!(alloc.mode, ArRingMode::StandardAlloc);
    assert!(
        alloc
            .fallback_reason
            .unwrap()
            .contains("memfd creation failed")
    );

    let backend = MockRegistrar::new(false, false, false);
    let err = alloc_ar_mr_with_fallback(&backend, 4096, test_access(), None).unwrap_err();
    assert!(matches!(err, DistError::Protocol(_)));
    assert!(err.to_string().contains("fallback chain"));
}

#[test]
fn drop_order_unregisters_hip_host_mrs_before_mr_mappings() {
    let order = MR_TEARDOWN_ORDER;
    assert_eq!(
        order,
        [
            MrTeardownPhase::RemoveFastRegistryEntry,
            MrTeardownPhase::UnregisterHipHostRegistrations,
            MrTeardownPhase::DropSendMr,
            MrTeardownPhase::DropRecvMr,
            MrTeardownPhase::DropArRingMr,
        ]
    );
    let pos = |phase| order.iter().position(|&p| p == phase).unwrap();
    assert!(
        pos(MrTeardownPhase::UnregisterHipHostRegistrations) < pos(MrTeardownPhase::DropSendMr)
    );
    assert!(
        pos(MrTeardownPhase::UnregisterHipHostRegistrations) < pos(MrTeardownPhase::DropRecvMr)
    );
    assert!(
        pos(MrTeardownPhase::UnregisterHipHostRegistrations) < pos(MrTeardownPhase::DropArRingMr)
    );

    let key = MrKey {
        send_hptr: 0x3100_0000,
        send_len: 4096,
        recv_hptr: 0x3200_0000,
        recv_len: 4096,
    };
    let mut observed = Vec::new();
    cleanup_mr_registrations(Some(key), |phase| observed.push(phase));
    assert_eq!(
        observed,
        vec![
            MrTeardownPhase::RemoveFastRegistryEntry,
            MrTeardownPhase::UnregisterHipHostRegistrations,
        ]
    );
    let mut none_observed = Vec::new();
    cleanup_mr_registrations(None, |phase| none_observed.push(phase));
    assert!(none_observed.is_empty());
}

struct AlignedBuf {
    ptr: *mut u8,
    alloc_len: usize,
}

impl AlignedBuf {
    fn new(len: usize) -> Self {
        let alloc_len = len.max(1);
        let layout = std::alloc::Layout::from_size_align(alloc_len, 64).unwrap();
        // SAFETY: layout has non-zero size and a valid power-of-two alignment.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null());
        Self { ptr, alloc_len }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        let layout = std::alloc::Layout::from_size_align(self.alloc_len, 64).unwrap();
        // SAFETY: `self.ptr` came from `alloc_zeroed` with the same layout above.
        unsafe { std::alloc::dealloc(self.ptr, layout) };
    }
}

// SAFETY: test-only aligned buffer is exclusively owned by its ring wrapper.
unsafe impl Send for AlignedBuf {}

type DropLog = Arc<Mutex<Vec<&'static str>>>;

#[derive(Clone)]
enum ExportMode {
    Fail(&'static str),
    Memfd,
}

struct MockCoherentRing {
    buf: AlignedBuf,
    len: usize,
    export: ExportMode,
    drop_log: Option<DropLog>,
}

impl MockCoherentRing {
    fn new(len: usize, export: ExportMode, drop_log: Option<DropLog>) -> Self {
        Self {
            buf: AlignedBuf::new(len),
            len,
            export,
            drop_log,
        }
    }
}

impl std::fmt::Debug for MockCoherentRing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MockCoherentRing")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl CoherentArRing for MockCoherentRing {
    fn len(&self) -> usize {
        self.len
    }

    fn host_ptr(&self) -> *const u8 {
        self.buf.ptr.cast_const()
    }

    fn device_ptr(&self) -> Option<*mut std::ffi::c_void> {
        Some(self.buf.ptr.cast())
    }

    fn try_export_dmabuf(&self) -> std::result::Result<OwnedFd, String> {
        match &self.export {
            ExportMode::Fail(reason) => Err((*reason).to_owned()),
            ExportMode::Memfd => create_memfd_for_mr(self.len, "mock-coherent-ring-export"),
        }
    }
}

impl Drop for MockCoherentRing {
    fn drop(&mut self) {
        if let Some(log) = &self.drop_log {
            log.lock().unwrap().push("coherent-ring-drop");
        }
    }
}

struct MockCoherentRingFactory {
    export: ExportMode,
    create_error: Option<&'static str>,
    drop_log: Option<DropLog>,
    calls: std::cell::RefCell<Vec<usize>>,
}

impl MockCoherentRingFactory {
    fn new(export: ExportMode) -> Self {
        Self {
            export,
            create_error: None,
            drop_log: None,
            calls: std::cell::RefCell::new(Vec::new()),
        }
    }

    fn with_create_error(mut self, reason: &'static str) -> Self {
        self.create_error = Some(reason);
        self
    }
}

impl CoherentArRingFactory for MockCoherentRingFactory {
    fn create(&self, len: usize) -> std::result::Result<Box<dyn CoherentArRing>, String> {
        self.calls.borrow_mut().push(len);
        if let Some(reason) = self.create_error {
            return Err(reason.to_owned());
        }
        Ok(Box::new(MockCoherentRing::new(
            len,
            self.export.clone(),
            self.drop_log.clone(),
        )))
    }
}

struct TrackedMr {
    name: &'static str,
    events: DropLog,
}

impl std::fmt::Debug for TrackedMr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name)
    }
}

impl Drop for TrackedMr {
    fn drop(&mut self) {
        self.events.lock().unwrap().push(self.name);
    }
}

#[test]
fn coherent_ar_ring_rejects_zero_and_over_cap_before_factory() {
    let backend = MockRegistrar::new(true, true, true);
    let factory = MockCoherentRingFactory::new(ExportMode::Fail("unused"));
    for len in [0usize, MAX_COHERENT_AR_RING_BYTES + 1] {
        let err =
            alloc_ar_mr_with_coherent_ring(&backend, len, test_access(), None, Some(&factory))
                .unwrap_err();
        assert!(matches!(err, DistError::InvalidArg(_)));
    }
    assert!(factory.calls.borrow().is_empty());
    assert!(backend.calls.borrow().is_empty());
}

#[test]
fn coherent_ar_ring_direct_host_registration_with_export_fallback_telemetry() {
    let backend = MockRegistrar::new(true, true, true);
    let factory = MockCoherentRingFactory::new(ExportMode::Fail(
        "hsa_amd_portable_export_dmabuf unavailable",
    ));
    let path = alloc_ar_mr_with_coherent_ring(&backend, 4096, test_access(), None, Some(&factory))
        .unwrap();
    assert_eq!(path.mode(), ArRingMode::CoherentHostRing);
    assert_eq!(path.mode().as_str(), "coherent-host-ring");
    assert_eq!(path.len(), 4096);
    assert_eq!(path.payload_offset(), AR_RING_MAILBOX_BYTES);
    assert!(path.device_ptr().is_some());
    assert!(path.mailbox().is_some());
    let reason = path.fallback_reason().expect("fallback reason recorded");
    assert!(reason.contains("DMA-BUF export unavailable"));
    assert!(reason.contains("hsa_amd_portable_export_dmabuf unavailable"));
    assert_eq!(*factory.calls.borrow(), vec![4096]);
    assert_eq!(*backend.calls.borrow(), vec!["local"]);
}

#[test]
fn coherent_ar_ring_dmabuf_export_uses_reg_mr_dmabuf() {
    let backend = MockRegistrar::new(true, true, true);
    let factory = MockCoherentRingFactory::new(ExportMode::Memfd);
    let path = alloc_ar_mr_with_coherent_ring(&backend, 4096, test_access(), None, Some(&factory))
        .unwrap();
    assert_eq!(path.mode(), ArRingMode::ExternalDmaBuf);
    assert_eq!(path.mode().as_str(), "external-dmabuf");
    assert_eq!(path.len(), 4096);
    assert!(path.device_ptr().is_some());
    assert!(path.mailbox().is_some());
    assert!(path.fallback_reason().is_none());
    assert_eq!(*backend.calls.borrow(), vec!["dmabuf"]);

    let backend = MockRegistrar::new(true, true, true);
    let factory = MockCoherentRingFactory::new(ExportMode::Fail("unused"));
    let fd = create_memfd_for_mr(4096, "caller-dmabuf").unwrap();
    let path =
        alloc_ar_mr_with_coherent_ring(&backend, 4096, test_access(), Some(fd), Some(&factory))
            .unwrap();
    assert_eq!(path.mode(), ArRingMode::ExternalDmaBuf);
    assert!(factory.calls.borrow().is_empty());
    assert_eq!(*backend.calls.borrow(), vec!["dmabuf"]);
}

#[test]
fn coherent_ar_ring_falls_back_to_shared_mr_chain_with_reasons() {
    let backend = MockRegistrar::new(true, true, true).with_local_ok(false);
    let factory = MockCoherentRingFactory::new(ExportMode::Fail("no dma-buf export"));
    let path = alloc_ar_mr_with_coherent_ring(&backend, 4096, test_access(), None, Some(&factory))
        .unwrap();
    assert_eq!(path.mode(), ArRingMode::ExternalFd);
    let reason = path.fallback_reason().expect("fallback reason recorded");
    assert!(reason.contains("coherent ring DMA-BUF export unavailable"));
    assert!(reason.contains("coherent host MR registration failed"));
    assert_eq!(*backend.calls.borrow(), vec!["local", "memfd", "fd"]);

    let backend = MockRegistrar::new(true, true, true);
    let factory = MockCoherentRingFactory::new(ExportMode::Memfd)
        .with_create_error("hipHostMalloc unavailable");
    let path = alloc_ar_mr_with_coherent_ring(&backend, 4096, test_access(), None, Some(&factory))
        .unwrap();
    assert_eq!(path.mode(), ArRingMode::ExternalFd);
    let reason = path.fallback_reason().expect("fallback reason recorded");
    assert!(reason.contains("hipHostMalloc unavailable"));
    assert_eq!(*backend.calls.borrow(), vec!["memfd", "fd"]);
}

#[test]
fn coherent_teardown_unregisters_then_drops_ring_then_backing_mr() {
    let events: DropLog = Arc::new(Mutex::new(Vec::new()));
    let key = MrKey {
        send_hptr: 0x4100_0000,
        send_len: 4096,
        recv_hptr: 0x4200_0000,
        recv_len: 4096,
    };
    cleanup_mr_registrations(Some(key), |phase| {
        if phase == MrTeardownPhase::UnregisterHipHostRegistrations {
            events.lock().unwrap().push("unregister_rdma_mr");
        }
    });
    let slot = CoherentHostRingSlot {
        coherent_ring: Box::new(MockCoherentRing::new(
            4096,
            ExportMode::Fail("unused"),
            Some(events.clone()),
        )),
        local_mr: TrackedMr {
            name: "backing-mr",
            events: events.clone(),
        },
        len: 4096,
        fallback_reason: None,
        payload_offset: AR_RING_MAILBOX_BYTES,
    };
    drop(slot);
    assert_eq!(
        *events.lock().unwrap(),
        vec!["unregister_rdma_mr", "backing-mr", "coherent-ring-drop"]
    );

    let shared_events: DropLog = Arc::new(Mutex::new(Vec::new()));
    let alloc = ArMrAllocation {
        coherent_guard: Some(Box::new(MockCoherentRing::new(
            4096,
            ExportMode::Fail("unused"),
            Some(shared_events.clone()),
        ))),
        mr: TrackedMr {
            name: "shared-backing-mr",
            events: shared_events.clone(),
        },
        mode: ArRingMode::ExternalDmaBuf,
        len: 4096,
        fallback_reason: None,
        payload_offset: AR_RING_MAILBOX_BYTES,
    };
    drop(alloc);
    assert_eq!(
        *shared_events.lock().unwrap(),
        vec!["coherent-ring-drop", "shared-backing-mr"]
    );
}
