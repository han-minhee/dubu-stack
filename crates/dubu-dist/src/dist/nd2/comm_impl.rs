//! `CommBackend` implementation over `microsoft/windows-usb4-rdma` NDv2 two-sided `Send`/`Receive`.

use crate::dist::hetero::NodeCapability;
use crate::dist::net::PeerLinkInfo;
use crate::dist::types::{CommBackend, CommStats, DistError, Result, WireDType};

use super::ffi::{NDPROV_MAX_QUEUE_DEPTH, RDMA_PAGE_SIZE};

/// Wire header prefixed to every chunk sent over an NDv2 two-sided ring slot.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nd2MsgHeader {
    pub magic: u32,
    pub payload_len: u32,
    pub tag: u64,
}

impl Nd2MsgHeader {
    pub const MAGIC: u32 = 0x3244_4E44; // "DND2" LE
    pub const SIZE: usize = std::mem::size_of::<Self>();

    pub fn encode(self) -> [u8; Self::SIZE] {
        let mut out = [0u8; Self::SIZE];
        out[0..4].copy_from_slice(&self.magic.to_le_bytes());
        out[4..8].copy_from_slice(&self.payload_len.to_le_bytes());
        out[8..16].copy_from_slice(&self.tag.to_le_bytes());
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < Self::SIZE {
            return Err(DistError::Protocol("short ND2 message header".into()));
        }
        let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if magic != Self::MAGIC {
            return Err(DistError::Protocol(format!(
                "invalid ND2 message header magic 0x{magic:08X}"
            )));
        }
        let payload_len = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let tag = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        Ok(Self {
            magic,
            payload_len,
            tag,
        })
    }
}

/// Configuration for NDv2 pinned MR send/receive rings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nd2LinkConfig {
    pub slot_bytes: usize,
    pub send_depth: usize,
    pub recv_depth: usize,
}

impl Default for Nd2LinkConfig {
    fn default() -> Self {
        Self {
            slot_bytes: 64 * 1024,
            send_depth: 64,
            recv_depth: 64,
        }
    }
}

/// Page-aligned MR ring layout satisfying `windows-usb4-rdma` `v0.1.1` invariants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nd2RingLayout {
    pub slot_bytes: usize,
    pub send_depth: usize,
    pub recv_depth: usize,
    pub send_region_bytes: usize,
    pub recv_region_bytes: usize,
    pub total_bytes: usize,
}

impl Nd2RingLayout {
    pub fn from_config(cfg: Nd2LinkConfig) -> Result<Self> {
        let max_depth = NDPROV_MAX_QUEUE_DEPTH as usize;
        if cfg.send_depth == 0 || cfg.send_depth > max_depth {
            return Err(DistError::InvalidArg(format!(
                "ND2 send_depth {} out of range 1..={max_depth}",
                cfg.send_depth
            )));
        }
        if cfg.recv_depth == 0 || cfg.recv_depth > max_depth {
            return Err(DistError::InvalidArg(format!(
                "ND2 recv_depth {} out of range 1..={max_depth}",
                cfg.recv_depth
            )));
        }
        if cfg.slot_bytes < RDMA_PAGE_SIZE {
            return Err(DistError::InvalidArg(format!(
                "ND2 slot_bytes {} must be >= {RDMA_PAGE_SIZE}",
                cfg.slot_bytes
            )));
        }
        let slot_bytes = cfg
            .slot_bytes
            .checked_add(RDMA_PAGE_SIZE - 1)
            .ok_or_else(|| DistError::InvalidArg("ND2 slot_bytes overflow".into()))?
            & !(RDMA_PAGE_SIZE - 1);
        let send_region_bytes = slot_bytes
            .checked_mul(cfg.send_depth)
            .ok_or_else(|| DistError::InvalidArg("ND2 send region overflow".into()))?;
        let recv_region_bytes = slot_bytes
            .checked_mul(cfg.recv_depth)
            .ok_or_else(|| DistError::InvalidArg("ND2 recv region overflow".into()))?;
        let total_bytes = send_region_bytes
            .checked_add(recv_region_bytes)
            .ok_or_else(|| DistError::InvalidArg("ND2 total region overflow".into()))?;
        Ok(Self {
            slot_bytes,
            send_depth: cfg.send_depth,
            recv_depth: cfg.recv_depth,
            send_region_bytes,
            recv_region_bytes,
            total_bytes,
        })
    }

    #[inline]
    pub const fn max_payload_bytes(&self) -> usize {
        self.slot_bytes - Nd2MsgHeader::SIZE
    }

    #[inline]
    pub const fn send_offset(&self, slot: usize) -> usize {
        (slot % self.send_depth) * self.slot_bytes
    }

    #[inline]
    pub const fn recv_offset(&self, slot: usize) -> usize {
        self.send_region_bytes + (slot % self.recv_depth) * self.slot_bytes
    }
}

/// Distributed `CommBackend` backed by `microsoft/windows-usb4-rdma` NDv2.
pub struct Nd2Comm {
    rank: usize,
    world_size: usize,
    wire_dtype: WireDType,
    peer_caps: Vec<NodeCapability>,
    peer_links: Vec<PeerLinkInfo>,
    stats: crate::dist::types::AtomicCommStats,
    #[cfg(target_os = "windows")]
    peers: Vec<Option<std::sync::Mutex<win::Nd2Peer>>>,
    #[cfg(target_os = "windows")]
    ctrl: crate::dist::bootstrap::BootstrapCtrl,
}

impl Nd2Comm {
    /// Connect all ranks via `bootstrap_addr` rendezvous for peer `/30` IPv4 addresses.
    #[cfg(target_os = "windows")]
    pub fn connect_with_capability(
        rank: usize,
        world_size: usize,
        bootstrap_addr: &str,
        usb4_addr: Option<&str>,
        wire_dtype: WireDType,
        local_cap: Option<NodeCapability>,
    ) -> Result<Self> {
        let probe = super::probe_nd2();
        if !probe.available {
            let reason = probe
                .reason
                .unwrap_or_else(|| "no USB4 NDv2 adapter".into());
            return Err(DistError::Unsupported(format!(
                "windows-nd2 unavailable: {reason}"
            )));
        }
        let local_ips = parse_local_ips(usb4_addr, &probe.adapter_addresses)?;
        if local_ips.is_empty() {
            return Err(DistError::Unsupported(
                "windows-nd2 found no usable local /30 IPv4 address".into(),
            ));
        }
        let base_port = std::env::var("DUBU_ND2_PORT")
            .ok()
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(super::DEFAULT_ND2_PORT);
        let listen_ip = local_ips[0];
        let local_addr =
            std::net::SocketAddrV4::new(listen_ip, base_port.saturating_add(rank as u16));
        let local_peer = crate::dist::bootstrap::BootstrapPeer {
            rank,
            endpoint_handle: [0u8; 20],
            mr_rkey: 0,
            mr_len: 0,
            tcp_addr: local_addr.to_string(),
            capability: local_cap,
        };
        let (all_peers, ctrl) = crate::dist::bootstrap::exchange_peers_with_ctrl(
            rank,
            world_size,
            bootstrap_addr,
            local_peer,
        )?;
        let layout = Nd2RingLayout::from_config(Nd2LinkConfig::default())?;
        let mut peers: Vec<Option<std::sync::Mutex<win::Nd2Peer>>> =
            (0..world_size).map(|_| None).collect();
        let mut peer_caps = Vec::with_capacity(world_size);
        let mut peer_links = Vec::with_capacity(world_size.saturating_sub(1));

        for bp in &all_peers {
            if let Some(c) = bp.capability.clone() {
                peer_caps.push(c);
            }
        }
        for remote in &all_peers {
            if remote.rank == rank {
                continue;
            }
            let remote_sa: std::net::SocketAddrV4 = remote.tcp_addr.parse().map_err(|e| {
                DistError::Protocol(format!("invalid peer ND2 addr '{}': {e}", remote.tcp_addr))
            })?;
            // Select a local /30 rail matching the peer subnet when multiple cables are present.
            let local_ip = select_matching_local_ip(&local_ips, *remote_sa.ip());
            let nd2_peer = if rank < remote.rank {
                win::Nd2Peer::accept(
                    std::net::SocketAddrV4::new(local_ip, local_addr.port()),
                    layout,
                )?
            } else {
                win::Nd2Peer::connect(local_ip, remote_sa, layout)?
            };
            peer_links.push(PeerLinkInfo {
                peer_rank: remote.rank,
                kind: crate::dist::net::PeerLinkKind::Usb4Rdma,
                local_addr: format!("{local_ip}:{}", local_addr.port()),
                remote_addr: remote_sa.to_string(),
                stripes: 1,
                link_speed_gbps: 40.0,
            });
            peers[remote.rank] = Some(std::sync::Mutex::new(nd2_peer));
        }

        Ok(Self {
            rank,
            world_size,
            wire_dtype,
            peer_caps,
            peer_links,
            stats: crate::dist::types::AtomicCommStats::default(),
            peers,
            ctrl,
        })
    }

    #[cfg(not(target_os = "windows"))]
    pub fn connect_with_capability(
        _rank: usize,
        _world_size: usize,
        _bootstrap_addr: &str,
        _usb4_addr: Option<&str>,
        _wire_dtype: WireDType,
        _local_cap: Option<NodeCapability>,
    ) -> Result<Self> {
        Err(DistError::Unsupported(
            "windows-nd2 transport requires Windows 11 with ndprov.dll (v0.1.1); use --transport usb4, usb4-ip, or usb4-rdma on Linux/macOS".into(),
        ))
    }

    #[cfg(target_os = "windows")]
    fn peer_send(&self, dst: usize, tag: u64, data: &[u8]) -> Result<()> {
        let peer_mutex = self
            .peers
            .get(dst)
            .and_then(Option::as_ref)
            .ok_or_else(|| DistError::InvalidArg(format!("no ND2 peer for rank {dst}")))?;
        let mut peer = peer_mutex.lock().unwrap_or_else(|e| e.into_inner());
        peer.send_tagged(tag, data)
    }

    #[cfg(target_os = "windows")]
    fn peer_recv(&self, src: usize, tag: u64, out: &mut [u8]) -> Result<()> {
        let peer_mutex = self
            .peers
            .get(src)
            .and_then(Option::as_ref)
            .ok_or_else(|| DistError::InvalidArg(format!("no ND2 peer for rank {src}")))?;
        let mut peer = peer_mutex.lock().unwrap_or_else(|e| e.into_inner());
        peer.recv_tagged(tag, out)
    }
}

#[cfg(target_os = "windows")]
fn parse_local_ips(
    usb4_addr: Option<&str>,
    discovered: &[std::net::Ipv4Addr],
) -> Result<Vec<std::net::Ipv4Addr>> {
    if let Some(raw) = usb4_addr.map(str::trim).filter(|s| !s.is_empty()) {
        let mut out = Vec::new();
        for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let ip_part = tok.split('/').next().unwrap_or(tok);
            let ip: std::net::Ipv4Addr = ip_part.parse().map_err(|e| {
                DistError::InvalidArg(format!("invalid usb4_addr IPv4 '{tok}': {e}"))
            })?;
            out.push(ip);
        }
        return Ok(out);
    }
    Ok(discovered.to_vec())
}

#[cfg(target_os = "windows")]
fn select_matching_local_ip(
    local_ips: &[std::net::Ipv4Addr],
    peer_ip: std::net::Ipv4Addr,
) -> std::net::Ipv4Addr {
    let peer_net = super::slash30_base(peer_ip);
    local_ips
        .iter()
        .copied()
        .find(|ip| super::slash30_base(*ip) == peer_net)
        .unwrap_or(local_ips[0])
}

impl CommBackend for Nd2Comm {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn transport_name(&self) -> &'static str {
        "windows-nd2"
    }

    fn wire_dtype(&self) -> WireDType {
        self.wire_dtype
    }

    fn peer_capabilities(&self) -> &[NodeCapability] {
        &self.peer_caps
    }

    fn peer_links(&self) -> &[PeerLinkInfo] {
        &self.peer_links
    }

    fn send_bytes(&self, dst_rank: usize, tag: u64, data: &[u8]) -> Result<()> {
        let t0 = std::time::Instant::now();
        #[cfg(target_os = "windows")]
        {
            self.peer_send(dst_rank, tag, data)?;
            self.stats
                .record(false, data.len() as u64, 0, t0.elapsed().as_micros() as u64);
            Ok(())
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (dst_rank, tag, data, t0);
            Err(DistError::Unsupported(
                "windows-nd2 requires Windows".into(),
            ))
        }
    }

    fn recv_bytes(&self, src_rank: usize, tag: u64, out: &mut [u8]) -> Result<()> {
        let t0 = std::time::Instant::now();
        #[cfg(target_os = "windows")]
        {
            self.peer_recv(src_rank, tag, out)?;
            self.stats
                .record(false, 0, out.len() as u64, t0.elapsed().as_micros() as u64);
            Ok(())
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (src_rank, tag, out, t0);
            Err(DistError::Unsupported(
                "windows-nd2 requires Windows".into(),
            ))
        }
    }

    fn all_reduce_sum_f32(&self, data: &mut [f32]) -> Result<()> {
        let t0 = std::time::Instant::now();
        if self.world_size <= 1 || data.is_empty() {
            return Ok(());
        }
        #[cfg(target_os = "windows")]
        {
            let elem_bytes = crate::dist::wire::wire_elem_bytes(self.wire_dtype);
            let n_bytes = data.len() * elem_bytes;
            let mut tx = vec![0u8; n_bytes];
            crate::dist::wire::pack_and_round_wire_floats_in_place(data, self.wire_dtype, &mut tx);
            let mut rx = vec![0u8; n_bytes];
            let tag = 0xA11E_0000_0000_0001;
            for peer in 0..self.world_size {
                if peer == self.rank {
                    continue;
                }
                if self.rank < peer {
                    self.peer_send(peer, tag, &tx)?;
                    self.peer_recv(peer, tag, &mut rx)?;
                } else {
                    self.peer_recv(peer, tag, &mut rx)?;
                    self.peer_send(peer, tag, &tx)?;
                }
                crate::dist::wire::add_wire_floats(&rx, self.wire_dtype, data);
            }
            let total = (n_bytes * (self.world_size - 1)) as u64;
            self.stats
                .record(true, total, total, t0.elapsed().as_micros() as u64);
            Ok(())
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (data, t0);
            Err(DistError::Unsupported(
                "windows-nd2 requires Windows".into(),
            ))
        }
    }

    fn all_reduce_argmax(&self, val: f32, idx: u32) -> Result<(f32, u32)> {
        if self.world_size <= 1 {
            return Ok((val, idx));
        }
        #[cfg(target_os = "windows")]
        {
            let mut best = (val, idx);
            let tx = crate::dist::command::encode_argmax_pair(val, idx);
            let mut rx = [0u8; 8];
            let tag = 0xA11E_0000_0000_0002;
            for peer in 0..self.world_size {
                if peer == self.rank {
                    continue;
                }
                if self.rank < peer {
                    self.peer_send(peer, tag, &tx)?;
                    self.peer_recv(peer, tag, &mut rx)?;
                } else {
                    self.peer_recv(peer, tag, &mut rx)?;
                    self.peer_send(peer, tag, &tx)?;
                }
                let pval = f32::from_le_bytes(rx[0..4].try_into().unwrap());
                let pidx = u32::from_le_bytes(rx[4..8].try_into().unwrap());
                if crate::dist::command::argmax_better(pval, pidx, best.0, best.1) {
                    best = (pval, pidx);
                }
            }
            Ok(best)
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (val, idx);
            Err(DistError::Unsupported(
                "windows-nd2 requires Windows".into(),
            ))
        }
    }

    fn all_gather_f32(&self, send: &[f32], recv: &mut [f32]) -> Result<()> {
        if recv.len() != send.len() * self.world_size {
            return Err(DistError::InvalidArg(format!(
                "all_gather_f32 length mismatch: recv={} != send={} * world={}",
                recv.len(),
                send.len(),
                self.world_size
            )));
        }
        let my_off = self.rank * send.len();
        recv[my_off..my_off + send.len()].copy_from_slice(send);
        if self.world_size <= 1 || send.is_empty() {
            return Ok(());
        }
        #[cfg(target_os = "windows")]
        {
            let n_bytes = send.len() * 4;
            let mut tx = vec![0u8; n_bytes];
            for (dst, &v) in tx.as_chunks_mut::<4>().0.iter_mut().zip(send.iter()) {
                *dst = v.to_le_bytes();
            }
            let mut rx = vec![0u8; n_bytes];
            let tag = 0xA11E_0000_0000_0003;
            for peer in 0..self.world_size {
                if peer == self.rank {
                    continue;
                }
                if self.rank < peer {
                    self.peer_send(peer, tag, &tx)?;
                    self.peer_recv(peer, tag, &mut rx)?;
                } else {
                    self.peer_recv(peer, tag, &mut rx)?;
                    self.peer_send(peer, tag, &tx)?;
                }
                let off = peer * send.len();
                for (dst, c) in recv[off..off + send.len()]
                    .iter_mut()
                    .zip(rx.as_chunks::<4>().0.iter())
                {
                    *dst = f32::from_le_bytes(*c);
                }
            }
            Ok(())
        }
        #[cfg(not(target_os = "windows"))]
        {
            Err(DistError::Unsupported(
                "windows-nd2 requires Windows".into(),
            ))
        }
    }

    fn barrier(&self) -> Result<()> {
        #[cfg(target_os = "windows")]
        {
            self.ctrl.barrier()
        }
        #[cfg(not(target_os = "windows"))]
        {
            Err(DistError::Unsupported(
                "windows-nd2 requires Windows".into(),
            ))
        }
    }

    fn broadcast_bytes(&self, root: usize, buf: &mut [u8]) -> Result<()> {
        if self.world_size <= 1 {
            return Ok(());
        }
        const BROADCAST_TAG: u64 = 0xB80A_DC00_0000_0001;
        if self.rank == root {
            for peer in 0..self.world_size {
                if peer != root {
                    self.send_bytes(peer, BROADCAST_TAG, buf)?;
                }
            }
            Ok(())
        } else {
            self.recv_bytes(root, BROADCAST_TAG, buf)
        }
    }

    fn stats(&self) -> CommStats {
        self.stats.snapshot()
    }

    fn reset_stats(&self) {
        self.stats.reset();
    }
}

#[cfg(target_os = "windows")]
mod win {
    use super::super::ffi::*;
    use super::{Nd2MsgHeader, Nd2RingLayout};
    use crate::dist::{DistError, Result};
    use std::alloc::{Layout, alloc_zeroed, dealloc};
    use std::collections::VecDeque;
    use std::ffi::c_void;
    use std::net::{Ipv4Addr, SocketAddrV4};

    const REQ_RECV_TAG: usize = 1usize << 63;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    struct OwnedHandle(*mut c_void);

    // SAFETY: Win32 kernel handle with exclusive ownership.
    unsafe impl Send for OwnedHandle {}

    impl Drop for OwnedHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Returned by `CreateOverlappedFile` and owned exclusively.
                unsafe {
                    let _ = CloseHandle(self.0);
                }
                self.0 = std::ptr::null_mut();
            }
        }
    }

    unsafe fn deregister_wait(mr: *mut IND2MemoryRegion) {
        if !mr.is_null() {
            let mut ov = Overlapped::default();
            // SAFETY: `mr` is live; `wait_ov` keeps `ov` valid until async completion finishes.
            let hr = unsafe { ((*(*mr).vtbl).deregister)(mr, &mut ov) };
            let _ = unsafe { wait_ov(mr.cast::<c_void>(), &mut ov, hr) };
        }
    }

    struct PageAlignedBuf {
        ptr: *mut u8,
        layout: Layout,
    }

    // SAFETY: Exclusively owned allocation.
    unsafe impl Send for PageAlignedBuf {}

    impl PageAlignedBuf {
        fn new(bytes: usize) -> Result<Self> {
            let layout = Layout::from_size_align(bytes, RDMA_PAGE_SIZE)
                .map_err(|e| DistError::InvalidArg(format!("invalid MR layout: {e}")))?;
            // SAFETY: `bytes >= RDMA_PAGE_SIZE` ensured by `Nd2RingLayout`.
            let ptr = unsafe { alloc_zeroed(layout) };
            if ptr.is_null() {
                return Err(DistError::Io(std::io::Error::new(
                    std::io::ErrorKind::OutOfMemory,
                    "failed to allocate page-aligned ND2 MR",
                )));
            }
            Ok(Self { ptr, layout })
        }
    }

    impl Drop for PageAlignedBuf {
        fn drop(&mut self) {
            // SAFETY: Dropped only after `IND2MemoryRegion::Deregister` and `Release`.
            unsafe {
                dealloc(self.ptr, self.layout);
            }
        }
    }

    unsafe fn com_release(ptr: *mut c_void) {
        if !ptr.is_null() {
            let unk = ptr.cast::<*const IUnknownVtbl>();
            // SAFETY: Caller guarantees `ptr` is a live COM interface pointer.
            unsafe {
                ((**unk).release)(ptr);
            }
        }
    }

    unsafe fn wait_ov(obj: *mut c_void, ov: &mut Overlapped, hr: i32) -> Result<()> {
        if hr == ND_PENDING {
            let vtbl = obj.cast::<*const IND2OverlappedVtbl>();
            // SAFETY: `obj` implements `IND2Overlapped` and `ov` stays pinned during wait.
            let res = unsafe { ((**vtbl).get_overlapped_result)(obj, ov, 1) };
            if !hr_is_ok(res) {
                return Err(DistError::Io(std::io::Error::other(format!(
                    "ND2 overlapped failed: {} (0x{:08X})",
                    hr_name(res),
                    res as u32
                ))));
            }
            return Ok(());
        }
        if !hr_is_ok(hr) {
            return Err(DistError::Io(std::io::Error::other(format!(
                "ND2 call failed: {} (0x{:08X})",
                hr_name(hr),
                hr as u32
            ))));
        }
        Ok(())
    }

    /// Connected peer NDv2 QP/MR/CQ. Drop order: `qp -> mr -> cq -> connector -> adapter -> provider`.
    pub(super) struct Nd2Peer {
        _provider: LoadedNd2Provider,
        adapter: *mut IND2Adapter,
        connector: *mut IND2Connector,
        cq: *mut IND2CompletionQueue,
        mr: *mut IND2MemoryRegion,
        qp: *mut IND2QueuePair,
        _ov_file: OwnedHandle,
        mr_token: u32,
        ring: PageAlignedBuf,
        layout: Nd2RingLayout,
        free_tx: VecDeque<usize>,
        rx_queue: VecDeque<(u64, Vec<u8>)>,
    }

    // SAFETY: Exclusively accessed under `Mutex<Nd2Peer>`.
    unsafe impl Send for Nd2Peer {}

    impl Nd2Peer {
        fn init_common(
            local_ip: Ipv4Addr,
            layout: Nd2RingLayout,
        ) -> Result<(
            LoadedNd2Provider,
            *mut IND2Adapter,
            *mut IND2CompletionQueue,
            *mut IND2MemoryRegion,
            *mut IND2QueuePair,
            *mut IND2Connector,
            OwnedHandle,
            u32,
            PageAlignedBuf,
        )> {
            let provider = LoadedNd2Provider::load()?;
            let adapter_id = provider.resolve_address(local_ip)?;
            let mut adapter_raw: *mut c_void = std::ptr::null_mut();
            // SAFETY: Live provider and resolved adapter ID.
            let hr = unsafe {
                ((*(*provider.as_ptr()).vtbl).open_adapter)(
                    provider.as_ptr(),
                    &IID_IND2_ADAPTER,
                    adapter_id,
                    &mut adapter_raw,
                )
            };
            if !hr_is_ok(hr) || adapter_raw.is_null() {
                return Err(DistError::Unsupported(format!(
                    "OpenAdapter failed: {} (0x{:08X})",
                    hr_name(hr),
                    hr as u32
                )));
            }
            let adapter = adapter_raw.cast::<IND2Adapter>();

            let mut ov_file: *mut c_void = std::ptr::null_mut();
            // SAFETY: Live adapter.
            let hr = unsafe { ((*(*adapter).vtbl).create_overlapped_file)(adapter, &mut ov_file) };
            if !hr_is_ok(hr) || ov_file.is_null() {
                unsafe { com_release(adapter_raw) };
                return Err(DistError::Unsupported(format!(
                    "CreateOverlappedFile failed: {} (0x{:08X})",
                    hr_name(hr),
                    hr as u32
                )));
            }
            let ov_handle = OwnedHandle(ov_file);

            let cq_depth = (layout.send_depth + layout.recv_depth) as u32;
            let mut cq_raw: *mut c_void = std::ptr::null_mut();
            // SAFETY: Live adapter and overlapped file handle.
            let hr = unsafe {
                ((*(*adapter).vtbl).create_completion_queue)(
                    adapter,
                    &IID_IND2_COMPLETION_QUEUE,
                    ov_file,
                    cq_depth,
                    0,
                    0,
                    &mut cq_raw,
                )
            };
            if !hr_is_ok(hr) || cq_raw.is_null() {
                unsafe { com_release(adapter_raw) };
                return Err(DistError::Unsupported(format!(
                    "CreateCompletionQueue failed: {} (0x{:08X})",
                    hr_name(hr),
                    hr as u32
                )));
            }
            let cq = cq_raw.cast::<IND2CompletionQueue>();

            let mut mr_raw: *mut c_void = std::ptr::null_mut();
            // SAFETY: Live adapter and overlapped file handle.
            let hr = unsafe {
                ((*(*adapter).vtbl).create_memory_region)(
                    adapter,
                    &IID_IND2_MEMORY_REGION,
                    ov_file,
                    &mut mr_raw,
                )
            };
            if !hr_is_ok(hr) || mr_raw.is_null() {
                unsafe {
                    com_release(cq_raw);
                    com_release(adapter_raw);
                }
                return Err(DistError::Unsupported(format!(
                    "CreateMemoryRegion failed: {} (0x{:08X})",
                    hr_name(hr),
                    hr as u32
                )));
            }
            let mr = mr_raw.cast::<IND2MemoryRegion>();

            let ring = PageAlignedBuf::new(layout.total_bytes)?;
            let mut ov = Overlapped::default();
            // SAFETY: `ring.ptr` is 4 KiB-aligned, length is a multiple of 4 KiB,
            // and `ND_MR_FLAG_ALLOW_LOCAL_WRITE` is accepted by `v0.1.1`.
            let hr = unsafe {
                ((*(*mr).vtbl).register)(
                    mr,
                    ring.ptr.cast::<c_void>(),
                    layout.total_bytes,
                    ND_MR_FLAG_ALLOW_LOCAL_WRITE,
                    &mut ov,
                )
            };
            unsafe { wait_ov(mr_raw, &mut ov, hr)? };
            // SAFETY: Registered MR.
            let mr_token = unsafe { ((*(*mr).vtbl).get_local_token)(mr) };

            let mut qp_raw: *mut c_void = std::ptr::null_mut();
            // SAFETY: Live adapter/CQ; `max_sge=1` per `ndprov.h`.
            let hr = unsafe {
                ((*(*adapter).vtbl).create_queue_pair)(
                    adapter,
                    &IID_IND2_QUEUE_PAIR,
                    cq_raw,
                    cq_raw,
                    std::ptr::null_mut(),
                    layout.recv_depth as u32,
                    layout.send_depth as u32,
                    1,
                    1,
                    0,
                    &mut qp_raw,
                )
            };
            if !hr_is_ok(hr) || qp_raw.is_null() {
                unsafe {
                    deregister_wait(mr);
                    com_release(mr_raw);
                    com_release(cq_raw);
                    com_release(adapter_raw);
                }
                return Err(DistError::Unsupported(format!(
                    "CreateQueuePair failed: {} (0x{:08X})",
                    hr_name(hr),
                    hr as u32
                )));
            }
            let qp = qp_raw.cast::<IND2QueuePair>();

            let mut conn_raw: *mut c_void = std::ptr::null_mut();
            // SAFETY: Live adapter and overlapped file handle.
            let hr = unsafe {
                ((*(*adapter).vtbl).create_connector)(
                    adapter,
                    &IID_IND2_CONNECTOR,
                    ov_file,
                    &mut conn_raw,
                )
            };
            if !hr_is_ok(hr) || conn_raw.is_null() {
                unsafe {
                    com_release(qp_raw);
                    deregister_wait(mr);
                    com_release(mr_raw);
                    com_release(cq_raw);
                    com_release(adapter_raw);
                }
                return Err(DistError::Unsupported(format!(
                    "CreateConnector failed: {} (0x{:08X})",
                    hr_name(hr),
                    hr as u32
                )));
            }
            Ok((
                provider,
                adapter,
                cq,
                mr,
                qp,
                conn_raw.cast::<IND2Connector>(),
                ov_handle,
                mr_token,
                ring,
            ))
        }

        fn post_recv(&mut self, slot: usize) -> Result<()> {
            let offset = self.layout.recv_offset(slot);
            // SAFETY: Bounded inside registered page-aligned MR.
            let ptr = unsafe { self.ring.ptr.add(offset) };
            let sge = Nd2Sge {
                buffer: ptr.cast::<c_void>(),
                buffer_length: self.layout.slot_bytes as u32,
                memory_region_token: self.mr_token,
            };
            let ctx = (REQ_RECV_TAG | slot) as *mut c_void;
            // SAFETY: Live QP and valid SGE.
            let hr = unsafe { ((*(*self.qp).vtbl).receive)(self.qp, ctx, &sge, 1) };
            if !hr_is_ok(hr) {
                return Err(DistError::Io(std::io::Error::other(format!(
                    "Receive failed: {} (0x{:08X})",
                    hr_name(hr),
                    hr as u32
                ))));
            }
            Ok(())
        }

        fn prime_recvs(&mut self) -> Result<()> {
            for slot in 0..self.layout.recv_depth {
                self.post_recv(slot)?;
            }
            Ok(())
        }

        pub(super) fn connect(
            local_ip: Ipv4Addr,
            remote: SocketAddrV4,
            layout: Nd2RingLayout,
        ) -> Result<Self> {
            let (provider, adapter, cq, mr, qp, connector, ov_file, mr_token, ring) =
                Self::init_common(local_ip, layout)?;
            let mut peer = Self {
                _provider: provider,
                adapter,
                connector,
                cq,
                mr,
                qp,
                _ov_file: ov_file,
                mr_token,
                ring,
                layout,
                free_tx: (0..layout.send_depth).collect(),
                rx_queue: VecDeque::new(),
            };
            peer.prime_recvs()?;
            let lsin = SockAddrIn::new(local_ip, 0);
            // SAFETY: Live connector and valid sockaddr.
            let hr = unsafe {
                ((*(*peer.connector).vtbl).bind)(
                    peer.connector,
                    &lsin,
                    std::mem::size_of::<SockAddrIn>() as u32,
                )
            };
            if !hr_is_ok(hr) {
                return Err(DistError::Io(std::io::Error::other(format!(
                    "Connector::Bind failed: {} (0x{:08X})",
                    hr_name(hr),
                    hr as u32
                ))));
            }
            let rsin = SockAddrIn::new(*remote.ip(), remote.port());
            let mut ov = Overlapped::default();
            // SAFETY: Live connector and QP.
            let hr = unsafe {
                ((*(*peer.connector).vtbl).connect)(
                    peer.connector,
                    peer.qp.cast::<c_void>(),
                    &rsin,
                    std::mem::size_of::<SockAddrIn>() as u32,
                    0,
                    0,
                    std::ptr::null(),
                    0,
                    &mut ov,
                )
            };
            unsafe { wait_ov(peer.connector.cast::<c_void>(), &mut ov, hr)? };
            let mut cov = Overlapped::default();
            // SAFETY: Complete handshake after Connect.
            let hr =
                unsafe { ((*(*peer.connector).vtbl).complete_connect)(peer.connector, &mut cov) };
            unsafe { wait_ov(peer.connector.cast::<c_void>(), &mut cov, hr)? };
            Ok(peer)
        }

        pub(super) fn accept(local: SocketAddrV4, layout: Nd2RingLayout) -> Result<Self> {
            let (provider, adapter, cq, mr, qp, connector, ov_file, mr_token, ring) =
                Self::init_common(*local.ip(), layout)?;
            let mut peer = Self {
                _provider: provider,
                adapter,
                connector,
                cq,
                mr,
                qp,
                _ov_file: ov_file,
                mr_token,
                ring,
                layout,
                free_tx: (0..layout.send_depth).collect(),
                rx_queue: VecDeque::new(),
            };
            let mut listener_ov_raw: *mut c_void = std::ptr::null_mut();
            // SAFETY: Live adapter.
            let hr = unsafe {
                ((*(*peer.adapter).vtbl).create_overlapped_file)(peer.adapter, &mut listener_ov_raw)
            };
            if !hr_is_ok(hr) || listener_ov_raw.is_null() {
                return Err(DistError::Unsupported(format!(
                    "CreateOverlappedFile (listener) failed: {} (0x{:08X})",
                    hr_name(hr),
                    hr as u32
                )));
            }
            let _listener_ov = OwnedHandle(listener_ov_raw);
            let mut l_raw: *mut c_void = std::ptr::null_mut();
            // SAFETY: Live adapter and overlapped file handle.
            let hr = unsafe {
                ((*(*peer.adapter).vtbl).create_listener)(
                    peer.adapter,
                    &IID_IND2_LISTENER,
                    listener_ov_raw,
                    &mut l_raw,
                )
            };
            if !hr_is_ok(hr) || l_raw.is_null() {
                return Err(DistError::Unsupported(format!(
                    "CreateListener failed: {} (0x{:08X})",
                    hr_name(hr),
                    hr as u32
                )));
            }
            let listener = l_raw.cast::<IND2Listener>();
            let res = (|| -> Result<()> {
                peer.prime_recvs()?;
                let sin = SockAddrIn::new(*local.ip(), local.port());
                // SAFETY: Live listener and valid sockaddr.
                let hr = unsafe {
                    ((*(*listener).vtbl).bind)(
                        listener,
                        &sin,
                        std::mem::size_of::<SockAddrIn>() as u32,
                    )
                };
                if !hr_is_ok(hr) {
                    return Err(DistError::Io(std::io::Error::other(format!(
                        "Listener::Bind failed: {} (0x{:08X})",
                        hr_name(hr),
                        hr as u32
                    ))));
                }
                // SAFETY: Bound listener.
                let hr = unsafe { ((*(*listener).vtbl).listen)(listener, 4) };
                if !hr_is_ok(hr) {
                    return Err(DistError::Io(std::io::Error::other(format!(
                        "Listener::Listen failed: {} (0x{:08X})",
                        hr_name(hr),
                        hr as u32
                    ))));
                }
                let mut lov = Overlapped::default();
                // SAFETY: Live listener and connector.
                let hr = unsafe {
                    ((*(*listener).vtbl).get_connection_request)(
                        listener,
                        peer.connector.cast::<c_void>(),
                        &mut lov,
                    )
                };
                unsafe { wait_ov(l_raw, &mut lov, hr)? };
                let mut aov = Overlapped::default();
                // SAFETY: Connection request queued on connector.
                let hr = unsafe {
                    ((*(*peer.connector).vtbl).accept)(
                        peer.connector,
                        peer.qp.cast::<c_void>(),
                        0,
                        0,
                        std::ptr::null(),
                        0,
                        &mut aov,
                    )
                };
                unsafe { wait_ov(peer.connector.cast::<c_void>(), &mut aov, hr)? };
                Ok(())
            })();
            // SAFETY: Listener no longer needed.
            unsafe { com_release(l_raw) };
            res?;
            Ok(peer)
        }

        fn poll_once(&mut self) -> Result<bool> {
            let mut res = Nd2Result::default();
            // SAFETY: Live CQ and writable `res`.
            let n = unsafe { ((*(*self.cq).vtbl).get_results)(self.cq, &mut res, 1) };
            if n == 0 {
                return Ok(false);
            }
            if !hr_is_ok(res.status) {
                return Err(DistError::Io(std::io::Error::other(format!(
                    "ND2 completion failed: {} (0x{:08X})",
                    hr_name(res.status),
                    res.status as u32
                ))));
            }
            let ctx = res.request_context as usize;
            if (ctx & REQ_RECV_TAG) != 0 {
                let slot = ctx & !REQ_RECV_TAG;
                let offset = self.layout.recv_offset(slot);
                let got = res.bytes_transferred as usize;
                // SAFETY: Slot returned by CQ completion.
                let slice = unsafe { std::slice::from_raw_parts(self.ring.ptr.add(offset), got) };
                let hdr = Nd2MsgHeader::decode(slice)?;
                let plen = hdr.payload_len as usize;
                if Nd2MsgHeader::SIZE + plen > got {
                    return Err(DistError::Protocol("truncated ND2 chunk".into()));
                }
                let payload = slice[Nd2MsgHeader::SIZE..Nd2MsgHeader::SIZE + plen].to_vec();
                self.rx_queue.push_back((hdr.tag, payload));
                self.post_recv(slot)?;
            } else {
                self.free_tx.push_back(ctx);
            }
            Ok(true)
        }

        pub(super) fn send_tagged(&mut self, tag: u64, data: &[u8]) -> Result<()> {
            let max_chunk = self.layout.max_payload_bytes();
            let mut off = 0usize;
            while off < data.len() || (data.is_empty() && off == 0) {
                let chunk_len = (data.len() - off).min(max_chunk);
                let slot = loop {
                    if let Some(s) = self.free_tx.pop_front() {
                        break s;
                    }
                    if !self.poll_once()? {
                        std::hint::spin_loop();
                    }
                };
                let hdr = Nd2MsgHeader {
                    magic: Nd2MsgHeader::MAGIC,
                    payload_len: chunk_len as u32,
                    tag,
                }
                .encode();
                let total = Nd2MsgHeader::SIZE + chunk_len;
                let ring_off = self.layout.send_offset(slot);
                // SAFETY: Slot is exclusively owned while absent from `free_tx`.
                let dst =
                    unsafe { std::slice::from_raw_parts_mut(self.ring.ptr.add(ring_off), total) };
                dst[..Nd2MsgHeader::SIZE].copy_from_slice(&hdr);
                if chunk_len > 0 {
                    dst[Nd2MsgHeader::SIZE..].copy_from_slice(&data[off..off + chunk_len]);
                }
                let sge = Nd2Sge {
                    buffer: dst.as_mut_ptr().cast::<c_void>(),
                    buffer_length: total as u32,
                    memory_region_token: self.mr_token,
                };
                // SAFETY: Live QP and page-aligned SGE within registered MR.
                let hr =
                    unsafe { ((*(*self.qp).vtbl).send)(self.qp, slot as *mut c_void, &sge, 1, 0) };
                if !hr_is_ok(hr) {
                    self.free_tx.push_front(slot);
                    return Err(DistError::Io(std::io::Error::other(format!(
                        "Send failed: {} (0x{:08X})",
                        hr_name(hr),
                        hr as u32
                    ))));
                }
                off += chunk_len;
                if data.is_empty() {
                    break;
                }
            }
            Ok(())
        }

        pub(super) fn recv_tagged(&mut self, tag: u64, out: &mut [u8]) -> Result<()> {
            let mut filled = 0usize;
            while filled < out.len() || (out.is_empty() && filled == 0) {
                let idx = self.rx_queue.iter().position(|(t, _)| *t == tag);
                if let Some(i) = idx {
                    let (_, chunk) = self.rx_queue.remove(i).unwrap();
                    let take = chunk.len().min(out.len() - filled);
                    out[filled..filled + take].copy_from_slice(&chunk[..take]);
                    filled += take;
                    if out.is_empty() {
                        break;
                    }
                    continue;
                }
                if !self.poll_once()? {
                    std::hint::spin_loop();
                }
            }
            Ok(())
        }
    }

    impl Drop for Nd2Peer {
        fn drop(&mut self) {
            // SAFETY: Reverse creation order before MR buffer, handles, and DLL unload.
            unsafe {
                let mut ov = Overlapped::default();
                let hr = ((*(*self.connector).vtbl).disconnect)(self.connector, &mut ov);
                let _ = wait_ov(self.connector.cast::<c_void>(), &mut ov, hr);
                let _ = ((*(*self.qp).vtbl).flush)(self.qp);
                com_release(self.qp.cast::<c_void>());
                deregister_wait(self.mr);
                com_release(self.mr.cast::<c_void>());
                com_release(self.cq.cast::<c_void>());
                com_release(self.connector.cast::<c_void>());
                com_release(self.adapter.cast::<c_void>());
            }
        }
    }
}
