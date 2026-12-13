use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::bootstrap::{BootstrapPeer, exchange_peers_with_ctrl};
use crate::net::{
    PeerLinkInfo, PeerLinkKind, Usb4Interface, default_stripe_count,
    discover_usb4_interfaces_with_override, is_link_local_ipv4, is_local_usb4_ip, tune_tcp_stream,
};
use crate::{
    AtomicCommStats, CommBackend, CommStats, DistError, MAX_CMD_FRAME_BYTES, NodeCapability,
    Result, WireDType, add_wire_floats, encode_argmax_pair, pack_and_round_wire_floats,
    pack_argmax_batch, pack_wire_floats, reduce_argmax_batch, reduce_argmax_pair,
    sum_bf16_slices_to_bf16, unpack_wire_floats, validate_argmax_batch, wire_elem_bytes,
};

const TCP_TAG_ALLREDUCE_SUM: u64 = 0x7C90_0001;
const TCP_TAG_ALLREDUCE_ARGMAX: u64 = 0x7C90_0002;
const TCP_TAG_ALLREDUCE_ARGMAX_BATCH: u64 = 0x7C90_0003;
const TCP_TAG_ALLGATHER: u64 = 0x7C90_0004;
const TCP_TAG_BROADCAST: u64 = 0x7C90_0005;
const TCP_TAG_BARRIER: u64 = 0x7C90_0006;
const TCP_TAG_ALLREDUCE_BF16_PEERS: u64 = 0x7C90_0007;
const TCP_TAG_CMD_FRAME: u64 = 0x7C90_0008;

const USB4_STREAM_MAGIC: u32 = 0x5534_5354; // "U4ST"
const STRIPE_NEG_MAGIC: u32 = 0x5354_5250; // "STRP"
const COALESCE_WRITE_LIMIT: usize = 64 * 1024;
const STRIPE_THRESHOLD: usize = 64 * 1024;
const STRIPE_CHUNK_BYTES: usize = 1024 * 1024;
const ALLREDUCE_CHUNK_ELEMS: usize = 524_288;
const MAX_DRAIN_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Clone, Default)]
pub struct TcpConnectOptions {
    pub allow_usb4_upgrade: bool,
    pub require_usb4_ip: bool,
    pub explicit_usb4_addr: Option<String>,
}

fn dist_io_timeout() -> Duration {
    let secs = std::env::var("DUBU_DIST_TIMEOUT_SECS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .map(|s| s.max(1))
        .unwrap_or(60);
    Duration::from_secs(secs)
}

struct TxStreamState {
    stream: TcpStream,
    scratch: Vec<u8>,
}

struct StreamPair {
    tx: Mutex<TxStreamState>,
    rx: Mutex<TcpStream>,
}

impl StreamPair {
    fn from_stream(stream: TcpStream, high_speed: bool) -> Result<Self> {
        stream.set_nonblocking(false)?;
        let io_timeout = dist_io_timeout();
        stream.set_read_timeout(Some(io_timeout))?;
        stream.set_write_timeout(Some(io_timeout))?;
        tune_tcp_stream(&stream, high_speed);
        let rx_stream = stream.try_clone()?;
        Ok(Self {
            tx: Mutex::new(TxStreamState {
                stream,
                scratch: Vec::with_capacity(16 + COALESCE_WRITE_LIMIT),
            }),
            rx: Mutex::new(rx_stream),
        })
    }
}

#[derive(Clone, Copy, Default)]
struct StripeSliceJob {
    ptr: usize,
    len: usize,
    tag: u64,
    peer_rank: usize,
    idle_wait: bool,
}

struct SidePoolInner {
    generation: u64,
    pending: usize,
    shutdown: bool,
    jobs: Vec<StripeSliceJob>,
    first_err: Option<DistError>,
}

struct SidePoolShared {
    inner: Mutex<SidePoolInner>,
    work_cvar: Condvar,
    done_cvar: Condvar,
}

struct StripeSidePool {
    shared: Arc<SidePoolShared>,
    call_guard: Mutex<()>,
    workers: Vec<JoinHandle<()>>,
}

struct SideDispatchGuard<'a> {
    _call_guard: std::sync::MutexGuard<'a, ()>,
    shared: Arc<SidePoolShared>,
    finished: bool,
}

impl<'a> SideDispatchGuard<'a> {
    fn finish(mut self) -> Result<()> {
        let mut g = self
            .shared
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while g.pending > 0 {
            g = self
                .shared
                .done_cvar
                .wait(g)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        self.finished = true;
        match g.first_err.take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

impl Drop for SideDispatchGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            let mut g = self
                .shared
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while g.pending > 0 {
                g = self
                    .shared
                    .done_cvar
                    .wait(g)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            let _ = g.first_err.take();
        }
    }
}

impl StripeSidePool {
    fn new(pairs: Vec<Arc<StreamPair>>, is_tx: bool, peer_rank: usize) -> Self {
        let k = pairs.len();
        let shared = Arc::new(SidePoolShared {
            inner: Mutex::new(SidePoolInner {
                generation: 0,
                pending: 0,
                shutdown: false,
                jobs: vec![StripeSliceJob::default(); k],
                first_err: None,
            }),
            work_cvar: Condvar::new(),
            done_cvar: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(k);
        let dir = if is_tx { "tx" } else { "rx" };
        for (idx, pair) in pairs.into_iter().enumerate() {
            let s = Arc::clone(&shared);
            let h = std::thread::Builder::new()
                .name(format!("dubu-{dir}-p{peer_rank}-s{idx}"))
                .spawn(move || {
                    let mut seen_gen = 0u64;
                    loop {
                        let job = {
                            let mut g = s
                                .inner
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            while g.generation == seen_gen && !g.shutdown {
                                g = s
                                    .work_cvar
                                    .wait(g)
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                            }
                            if g.shutdown {
                                break;
                            }
                            seen_gen = g.generation;
                            g.jobs[idx]
                        };

                        let res = if is_tx {
                            // SAFETY: Caller holds `SideDispatchGuard`, whose `finish()` and `Drop`
                            // both block until `pending == 0` before releasing the source slice.
                            let slice = unsafe {
                                if job.len == 0 {
                                    &[]
                                } else {
                                    std::slice::from_raw_parts(job.ptr as *const u8, job.len)
                                }
                            };
                            match pair.tx.lock() {
                                Ok(mut tx) => TcpComm::write_framed(&mut tx, job.tag, slice),
                                Err(_) => {
                                    Err(DistError::Protocol("tcp stripe tx mutex poisoned".into()))
                                }
                            }
                        } else {
                            // SAFETY: Caller holds `SideDispatchGuard`, whose `finish()` and `Drop`
                            // both block until `pending == 0`, and chunks are disjoint.
                            let slice = unsafe {
                                if job.len == 0 {
                                    &mut []
                                } else {
                                    std::slice::from_raw_parts_mut(job.ptr as *mut u8, job.len)
                                }
                            };
                            match pair.rx.lock() {
                                Ok(mut rx) => TcpComm::read_framed(
                                    &mut rx,
                                    job.peer_rank,
                                    job.tag,
                                    slice,
                                    job.idle_wait,
                                ),
                                Err(_) => {
                                    Err(DistError::Protocol("tcp stripe rx mutex poisoned".into()))
                                }
                            }
                        };

                        let mut g = s
                            .inner
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if let Err(e) = res
                            && g.first_err.is_none()
                        {
                            g.first_err = Some(e);
                        }
                        g.pending -= 1;
                        if g.pending == 0 {
                            s.done_cvar.notify_all();
                        }
                    }
                })
                .expect("spawn tcp stripe worker");
            workers.push(h);
        }
        Self {
            shared,
            call_guard: Mutex::new(()),
            workers,
        }
    }

    /// Enqueue `jobs` onto all stripe workers and return a guard whose completion wait
    /// guarantees the backing slice pointers stay valid for the full I/O duration.
    ///
    /// # Safety
    /// All `(ptr, len)` regions in `jobs` must remain valid and (for RX) exclusively writable
    /// until the returned `SideDispatchGuard` completes or drops.
    unsafe fn start<'a>(&'a self, jobs: &[StripeSliceJob]) -> Result<SideDispatchGuard<'a>> {
        let call_guard = self
            .call_guard
            .lock()
            .map_err(|_| DistError::Protocol("tcp stripe pool call mutex poisoned".into()))?;
        {
            let mut g = self
                .shared
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            debug_assert_eq!(jobs.len(), g.jobs.len());
            g.jobs.copy_from_slice(jobs);
            g.pending = jobs.len();
            g.first_err = None;
            g.generation = g.generation.wrapping_add(1);
            self.shared.work_cvar.notify_all();
        }
        Ok(SideDispatchGuard {
            _call_guard: call_guard,
            shared: Arc::clone(&self.shared),
            finished: false,
        })
    }
}

impl Drop for StripeSidePool {
    fn drop(&mut self) {
        {
            let mut g = self
                .shared
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            g.shutdown = true;
            self.shared.work_cvar.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

struct PeerChannel {
    primary: Arc<StreamPair>,
    stripes: Vec<Arc<StreamPair>>,
    tx_pool: Option<StripeSidePool>,
    rx_pool: Option<StripeSidePool>,
}

impl PeerChannel {
    fn new(primary: StreamPair, stripes: Vec<StreamPair>, peer_rank: usize) -> Self {
        let primary = Arc::new(primary);
        let stripes: Vec<Arc<StreamPair>> = stripes.into_iter().map(Arc::new).collect();
        let (tx_pool, rx_pool) = if stripes.is_empty() {
            (None, None)
        } else {
            let mut all_pairs = Vec::with_capacity(1 + stripes.len());
            all_pairs.push(Arc::clone(&primary));
            all_pairs.extend(stripes.iter().cloned());
            let tx = StripeSidePool::new(all_pairs.clone(), true, peer_rank);
            let rx = StripeSidePool::new(all_pairs, false, peer_rank);
            (Some(tx), Some(rx))
        };
        Self {
            primary,
            stripes,
            tx_pool,
            rx_pool,
        }
    }

    fn stream_count(&self) -> usize {
        1 + self.stripes.len()
    }
}

#[derive(Default)]
struct CollectiveScratch {
    send: Vec<u8>,
    recv: Vec<u8>,
    acc: Vec<f32>,
    peer_bufs: Vec<Vec<u8>>,
    sum_buf: Vec<u8>,
}

/// Full-mesh `TCP_NODELAY` & multi-stream USB4-IP communication backend.
pub struct TcpComm {
    rank: usize,
    world_size: usize,
    wire: WireDType,
    peers: Vec<Option<PeerChannel>>,
    peer_links: Vec<PeerLinkInfo>,
    capabilities: Vec<NodeCapability>,
    transport_label: &'static str,
    collective_lock: Mutex<CollectiveScratch>,
    stats: AtomicCommStats,
}

fn bind_usb4_listeners(ifaces: &[Usb4Interface]) -> Vec<(TcpListener, Usb4Interface, SocketAddr)> {
    let mut out = Vec::new();
    for iface in ifaces {
        if let Ok(listener) = TcpListener::bind(SocketAddr::new(IpAddr::V4(iface.ipv4), 0))
            && let Ok(addr) = listener.local_addr()
        {
            let _ = listener.set_nonblocking(true);
            out.push((listener, iface.clone(), addr));
        }
    }
    out
}

fn write_usb4_hello(stream: &mut TcpStream, my_rank: usize, stripe_idx: u32) -> Result<()> {
    let mut hello = [0u8; 12];
    hello[0..4].copy_from_slice(&USB4_STREAM_MAGIC.to_le_bytes());
    hello[4..8].copy_from_slice(&(my_rank as u32).to_le_bytes());
    hello[8..12].copy_from_slice(&stripe_idx.to_le_bytes());
    stream.write_all(&hello)?;
    stream.flush()?;
    Ok(())
}

fn dial_usb4_addrs(
    addrs: &[String],
    my_rank: usize,
    stripe_idx: u32,
    timeout_per_addr: Duration,
) -> Option<TcpStream> {
    for addr_str in addrs {
        let Ok(sa) = addr_str.parse::<SocketAddr>() else {
            continue;
        };
        if let Ok(mut s) = TcpStream::connect_timeout(&sa, timeout_per_addr) {
            let _ = s.set_nonblocking(false);
            let _ = s.set_nodelay(true);
            let _ = s.set_write_timeout(Some(Duration::from_secs(5)));
            if write_usb4_hello(&mut s, my_rank, stripe_idx).is_ok() {
                return Some(s);
            }
        }
    }
    None
}

fn accept_usb4_stream(
    listeners: &[(TcpListener, Usb4Interface, SocketAddr)],
    stash: &mut Vec<(usize, u32, TcpStream)>,
    expected_peer: usize,
    expected_stripe: u32,
    timeout: Duration,
) -> Result<Option<TcpStream>> {
    if let Some(pos) = stash
        .iter()
        .position(|(r, st, _)| *r == expected_peer && *st == expected_stripe)
    {
        return Ok(Some(stash.remove(pos).2));
    }
    let deadline = Instant::now() + timeout;
    loop {
        for (listener, _, _) in listeners {
            match listener.accept() {
                Ok((mut s, _)) => {
                    s.set_nonblocking(false)?;
                    s.set_nodelay(true)?;
                    s.set_read_timeout(Some(Duration::from_secs(3)))?;
                    let mut hello = [0u8; 12];
                    if s.read_exact(&mut hello).is_err() {
                        continue;
                    }
                    let magic = u32::from_le_bytes(hello[0..4].try_into().unwrap());
                    if magic != USB4_STREAM_MAGIC {
                        continue;
                    }
                    let peer_rank = u32::from_le_bytes(hello[4..8].try_into().unwrap()) as usize;
                    let stripe_idx = u32::from_le_bytes(hello[8..12].try_into().unwrap());
                    if peer_rank == expected_peer && stripe_idx == expected_stripe {
                        return Ok(Some(s));
                    }
                    stash.push((peer_rank, stripe_idx, s));
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {}
                Err(_) => {}
            }
        }
        if Instant::now() >= deadline {
            return Ok(None);
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn try_upgrade_to_usb4(
    rank: usize,
    peer_rank: usize,
    base_stream: &mut TcpStream,
    usb4_listeners: &[(TcpListener, Usb4Interface, SocketAddr)],
    usb4_ifaces: &[Usb4Interface],
    peer_usb4_addrs: &[String],
    stash: &mut Vec<(usize, u32, TcpStream)>,
) -> Result<Option<(TcpStream, bool)>> {
    let local_ip = base_stream.local_addr().ok().map(|a| a.ip());
    let remote_ip = base_stream.peer_addr().ok().map(|a| a.ip());
    let already_usb4 = local_ip.is_some_and(|ip| is_local_usb4_ip(ip, usb4_ifaces).is_some())
        || (local_ip.is_some_and(is_link_local_ipv4) && remote_ip.is_some_and(is_link_local_ipv4));
    if already_usb4 {
        return Ok(None);
    }
    if remote_ip.is_some_and(|ip| ip.is_loopback()) {
        return Ok(None);
    }

    let can_local_listen = !usb4_listeners.is_empty();
    let can_peer_listen = !peer_usb4_addrs.is_empty();
    if !can_local_listen || !can_peer_listen {
        return Ok(None);
    }

    // Two-phase bidirectional upgrade so Windows Public Firewall on one side never blocks USB4-IP:
    // Phase A: lower rank dials higher rank's USB4 listener.
    // Phase B: if Phase A fails, higher rank dials lower rank's USB4 listener.
    let dial_timeout = Duration::from_millis(800);
    let accept_timeout = Duration::from_millis(1500);
    base_stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    base_stream.set_write_timeout(Some(Duration::from_secs(10)))?;

    let phase_order = [rank < peer_rank, rank > peer_rank];
    for &i_am_dialer in &phase_order {
        if i_am_dialer {
            if let Some(s) = dial_usb4_addrs(peer_usb4_addrs, rank, 0, dial_timeout) {
                base_stream.write_all(&[1u8])?;
                base_stream.flush()?;
                let mut ack = [0u8; 1];
                base_stream.read_exact(&mut ack)?;
                if ack[0] == 1 {
                    return Ok(Some((s, true)));
                }
            } else {
                base_stream.write_all(&[0u8])?;
                base_stream.flush()?;
                let mut ack = [0u8; 1];
                base_stream.read_exact(&mut ack)?;
            }
        } else {
            let mut status = [0u8; 1];
            base_stream.read_exact(&mut status)?;
            if status[0] == 1
                && let Some(s) =
                    accept_usb4_stream(usb4_listeners, stash, peer_rank, 0, accept_timeout)?
            {
                base_stream.write_all(&[1u8])?;
                base_stream.flush()?;
                return Ok(Some((s, false)));
            }
            base_stream.write_all(&[0u8])?;
            base_stream.flush()?;
        }
    }

    Ok(None)
}

fn negotiate_and_open_stripes(
    rank: usize,
    peer_rank: usize,
    primary: &mut TcpStream,
    i_dialed_primary: bool,
    is_usb4_ip: bool,
    usb4_listeners: &[(TcpListener, Usb4Interface, SocketAddr)],
    stash: &mut Vec<(usize, u32, TcpStream)>,
) -> Result<Vec<StreamPair>> {
    let desired = default_stripe_count(is_usb4_ip) as u16;
    let mut neg = [0u8; 8];
    neg[0..4].copy_from_slice(&STRIPE_NEG_MAGIC.to_le_bytes());
    neg[4..6].copy_from_slice(&desired.to_le_bytes());
    neg[6..8].copy_from_slice(&(u16::from(is_usb4_ip)).to_le_bytes());

    let mut peer_neg = [0u8; 8];
    if rank < peer_rank {
        primary.write_all(&neg)?;
        primary.flush()?;
        primary.read_exact(&mut peer_neg)?;
    } else {
        primary.read_exact(&mut peer_neg)?;
        primary.write_all(&neg)?;
        primary.flush()?;
    }
    let peer_magic = u32::from_le_bytes(peer_neg[0..4].try_into().unwrap());
    if peer_magic != STRIPE_NEG_MAGIC {
        return Err(DistError::Protocol(format!(
            "unexpected stripe negotiation magic 0x{peer_magic:X} from peer {peer_rank}"
        )));
    }
    let peer_desired = u16::from_le_bytes(peer_neg[4..6].try_into().unwrap());
    let agreed = (desired.min(peer_desired) as usize).clamp(1, 8);
    if agreed <= 1 {
        return Ok(Vec::new());
    }

    let mut stripes = Vec::with_capacity(agreed - 1);
    if i_dialed_primary {
        let mut len_b = [0u8; 2];
        primary.read_exact(&mut len_b)?;
        let addr_len = u16::from_le_bytes(len_b) as usize;
        if addr_len == 0 || addr_len > 128 {
            return Err(DistError::Protocol(format!(
                "invalid stripe listener addr len {addr_len}"
            )));
        }
        let mut addr_buf = vec![0u8; addr_len];
        primary.read_exact(&mut addr_buf)?;
        let target_addr = String::from_utf8(addr_buf)
            .map_err(|e| DistError::Protocol(format!("invalid stripe listener utf8: {e}")))?;

        let addrs = [target_addr];
        for stripe_idx in 1..agreed {
            let s = dial_usb4_addrs(&addrs, rank, stripe_idx as u32, Duration::from_secs(5))
                .ok_or_else(|| {
                    DistError::Timeout(format!(
                        "rank {rank} failed to open stripe {stripe_idx}/{agreed} to peer {peer_rank}"
                    ))
                })?;
            stripes.push(StreamPair::from_stream(s, is_usb4_ip)?);
        }
    } else {
        let local_ip = primary.local_addr()?.ip();
        let matching_existing = usb4_listeners
            .iter()
            .position(|(_, _, sa)| sa.ip() == local_ip);
        let temp_holder;
        let (active_slice, listener_addr): (
            &[(TcpListener, Usb4Interface, SocketAddr)],
            SocketAddr,
        ) = if let Some(idx) = matching_existing {
            (&usb4_listeners[idx..idx + 1], usb4_listeners[idx].2)
        } else {
            let l = TcpListener::bind(SocketAddr::new(local_ip, 0))?;
            let sa = l.local_addr()?;
            l.set_nonblocking(true)?;
            let placeholder_iface = Usb4Interface {
                name: "stripe-listener".into(),
                description: String::new(),
                ipv4: match local_ip {
                    IpAddr::V4(v4) => v4,
                    IpAddr::V6(_) => std::net::Ipv4Addr::UNSPECIFIED,
                },
                mtu: 1500,
                link_speed_gbps: if is_usb4_ip { 20.0 } else { 1.0 },
                kind: crate::net::Usb4LinkKind::EnvOverride,
                is_link_local: is_link_local_ipv4(local_ip),
                advisory: None,
            };
            temp_holder = [(l, placeholder_iface, sa)];
            (&temp_holder[..], sa)
        };

        let addr_str = listener_addr.to_string();
        let addr_bytes = addr_str.as_bytes();
        primary.write_all(&(addr_bytes.len() as u16).to_le_bytes())?;
        primary.write_all(addr_bytes)?;
        primary.flush()?;

        for stripe_idx in 1..agreed {
            let s = accept_usb4_stream(
                active_slice,
                stash,
                peer_rank,
                stripe_idx as u32,
                Duration::from_secs(10),
            )?
            .ok_or_else(|| {
                DistError::Timeout(format!(
                    "rank {rank} timed out waiting for stripe {stripe_idx}/{agreed} from peer {peer_rank}"
                ))
            })?;
            stripes.push(StreamPair::from_stream(s, is_usb4_ip)?);
        }
    }

    Ok(stripes)
}

impl TcpComm {
    pub fn connect(
        rank: usize,
        world_size: usize,
        bootstrap_addr: &str,
        wire: WireDType,
    ) -> Result<Self> {
        Self::connect_with_options(
            rank,
            world_size,
            bootstrap_addr,
            wire,
            None,
            TcpConnectOptions::default(),
        )
    }

    pub fn connect_with_capability(
        rank: usize,
        world_size: usize,
        bootstrap_addr: &str,
        wire: WireDType,
        local_cap: Option<NodeCapability>,
    ) -> Result<Self> {
        Self::connect_with_options(
            rank,
            world_size,
            bootstrap_addr,
            wire,
            local_cap,
            TcpConnectOptions::default(),
        )
    }

    pub fn connect_with_options(
        rank: usize,
        world_size: usize,
        bootstrap_addr: &str,
        wire: WireDType,
        local_cap: Option<NodeCapability>,
        opts: TcpConnectOptions,
    ) -> Result<Self> {
        let host_ip = bootstrap_addr
            .rsplit_once(':')
            .map(|(h, _)| h)
            .unwrap_or("0.0.0.0");
        let bind_ip = if rank == 0 && host_ip == "0.0.0.0" {
            "0.0.0.0".to_owned()
        } else if let Ok(addr) = bootstrap_addr.parse::<SocketAddr>() {
            if addr.ip().is_unspecified() {
                "127.0.0.1".to_owned()
            } else if rank == 0 {
                addr.ip().to_string()
            } else {
                local_ip_toward(bootstrap_addr).unwrap_or_else(|| "0.0.0.0".to_owned())
            }
        } else {
            local_ip_toward(bootstrap_addr).unwrap_or_else(|| host_ip.to_owned())
        };

        let listener = TcpListener::bind(format!("{bind_ip}:0"))?;
        let local_port = listener.local_addr()?.port();
        let advertised = format!("{bind_ip}:{local_port}");

        let bootstrap_is_loopback = bootstrap_addr
            .parse::<SocketAddr>()
            .is_ok_and(|sa| sa.ip().is_loopback());
        let usb4_active = (opts.allow_usb4_upgrade || opts.require_usb4_ip)
            && (!bootstrap_is_loopback
                || opts.explicit_usb4_addr.is_some()
                || opts.require_usb4_ip);
        let usb4_ifaces = if usb4_active {
            discover_usb4_interfaces_with_override(opts.explicit_usb4_addr.as_deref())
        } else {
            Vec::new()
        };
        let usb4_listeners = if usb4_active && !usb4_ifaces.is_empty() {
            bind_usb4_listeners(&usb4_ifaces)
        } else {
            Vec::new()
        };

        if opts.require_usb4_ip && usb4_listeners.is_empty() {
            return Err(DistError::Unsupported(format!(
                "no active USB4/Thunderbolt P2P IPv4 interface found on rank {rank} ({} {}); check cable, Windows USB4NET / macOS Thunderbolt Bridge, or pass --usb4-addr <IP> / DUBU_USB4_IP",
                std::env::consts::OS,
                std::env::consts::ARCH
            )));
        }

        let advertised_cap = if usb4_active || local_cap.is_some() {
            let mut c = local_cap.unwrap_or_default();
            if !usb4_listeners.is_empty() {
                c.has_usb4_ip = true;
                c.usb4_link_gbps = usb4_ifaces
                    .iter()
                    .map(|i| i.link_speed_gbps)
                    .fold(c.usb4_link_gbps, f64::max);
                c.usb4_addrs = usb4_listeners
                    .iter()
                    .map(|(_, _, sa)| sa.to_string())
                    .collect();
            }
            Some(c)
        } else {
            None
        };

        let (all_peers, ctrl) = exchange_peers_with_ctrl(
            rank,
            world_size,
            bootstrap_addr,
            BootstrapPeer {
                rank,
                endpoint_handle: [0u8; 20],
                mr_rkey: 0,
                mr_len: 0,
                tcp_addr: advertised,
                capability: advertised_cap,
            },
        )?;

        let capabilities: Vec<NodeCapability> = if all_peers.iter().all(|p| p.capability.is_some())
        {
            all_peers
                .iter()
                .filter_map(|p| p.capability.clone())
                .collect()
        } else {
            Vec::new()
        };

        let io_timeout = dist_io_timeout();
        let mut raw_peers = establish_base_mesh(
            rank, world_size, &listener, &all_peers, &ctrl, io_timeout, true,
        )?;
        drop(ctrl);

        let mut channels: Vec<Option<PeerChannel>> = (0..world_size).map(|_| None).collect();
        let mut peer_links = Vec::with_capacity(world_size.saturating_sub(1));
        let mut usb4_stash: Vec<(usize, u32, TcpStream)> = Vec::new();

        for peer_rank in 0..world_size {
            if peer_rank == rank {
                continue;
            }
            let (mut base_stream, i_dialed_base) = raw_peers[peer_rank].take().unwrap();
            let peer_usb4_addrs = all_peers
                .get(peer_rank)
                .and_then(|p| p.capability.as_ref())
                .map(|c| c.usb4_addrs.as_slice())
                .unwrap_or(&[]);

            let local_ip = base_stream.local_addr().ok().map(|a| a.ip());
            let remote_ip = base_stream.peer_addr().ok().map(|a| a.ip());
            let base_already_usb4 = usb4_active
                && (local_ip.is_some_and(|ip| is_local_usb4_ip(ip, &usb4_ifaces).is_some())
                    || (local_ip.is_some_and(is_link_local_ipv4)
                        && remote_ip.is_some_and(is_link_local_ipv4)));

            let upgraded = if usb4_active && !base_already_usb4 {
                try_upgrade_to_usb4(
                    rank,
                    peer_rank,
                    &mut base_stream,
                    &usb4_listeners,
                    &usb4_ifaces,
                    peer_usb4_addrs,
                    &mut usb4_stash,
                )?
            } else {
                None
            };

            let (mut primary_stream, i_dialed_primary, is_usb4_ip) =
                if let Some((usb4_s, dialed)) = upgraded {
                    (usb4_s, dialed, true)
                } else {
                    (base_stream, i_dialed_base, base_already_usb4)
                };
            primary_stream.set_read_timeout(Some(io_timeout))?;
            primary_stream.set_write_timeout(Some(io_timeout))?;

            if opts.require_usb4_ip && !is_usb4_ip {
                return Err(DistError::Unsupported(format!(
                    "USB4-IP link could not be established between rank {rank} ({:?}) and peer {peer_rank} ({peer_usb4_addrs:?}); check direct USB4 cable and Windows Firewall on USB4NET",
                    usb4_ifaces
                        .iter()
                        .map(|i| format!("{}:{}", i.name, i.ipv4))
                        .collect::<Vec<_>>(),
                )));
            }

            let stripes = negotiate_and_open_stripes(
                rank,
                peer_rank,
                &mut primary_stream,
                i_dialed_primary,
                is_usb4_ip,
                &usb4_listeners,
                &mut usb4_stash,
            )?;

            let local_addr_str = primary_stream
                .local_addr()
                .map(|a| a.to_string())
                .unwrap_or_default();
            let remote_addr_str = primary_stream
                .peer_addr()
                .map(|a| a.to_string())
                .unwrap_or_default();
            let link_speed_gbps = if is_usb4_ip {
                local_ip
                    .and_then(|ip| is_local_usb4_ip(ip, &usb4_ifaces))
                    .map(|i| i.link_speed_gbps)
                    .or_else(|| usb4_ifaces.first().map(|i| i.link_speed_gbps))
                    .unwrap_or(20.0)
            } else {
                0.0
            };
            let link_kind = if is_usb4_ip {
                PeerLinkKind::Usb4Ip
            } else {
                PeerLinkKind::Tcp
            };
            let total_stripes = 1 + stripes.len();
            let primary_pair = StreamPair::from_stream(primary_stream, is_usb4_ip)?;

            peer_links.push(PeerLinkInfo {
                peer_rank,
                kind: link_kind,
                local_addr: local_addr_str,
                remote_addr: remote_addr_str,
                stripes: total_stripes,
                link_speed_gbps,
            });
            channels[peer_rank] = Some(PeerChannel::new(primary_pair, stripes, peer_rank));
        }

        let transport_label = if peer_links.is_empty() {
            "tcp"
        } else if peer_links.iter().all(|l| l.kind == PeerLinkKind::Usb4Ip) {
            "usb4-ip"
        } else if peer_links.iter().any(|l| l.kind == PeerLinkKind::Usb4Ip) {
            "hybrid-usb4-ip"
        } else {
            "tcp"
        };

        Ok(Self {
            rank,
            world_size,
            wire,
            peers: channels,
            peer_links,
            capabilities,
            transport_label,
            collective_lock: Mutex::new(CollectiveScratch::default()),
            stats: AtomicCommStats::default(),
        })
    }

    fn peer_channel(&self, peer: usize) -> Result<&PeerChannel> {
        self.peers
            .get(peer)
            .and_then(|p| p.as_ref())
            .ok_or_else(|| DistError::InvalidArg(format!("no tcp peer {peer}")))
    }

    fn write_framed(tx: &mut TxStreamState, tag: u64, data: &[u8]) -> Result<()> {
        let mut hdr = [0u8; 16];
        hdr[0..8].copy_from_slice(&tag.to_le_bytes());
        hdr[8..16].copy_from_slice(&(data.len() as u64).to_le_bytes());
        if data.is_empty() {
            tx.stream.write_all(&hdr)?;
        } else if data.len() <= COALESCE_WRITE_LIMIT {
            tx.scratch.clear();
            tx.scratch.extend_from_slice(&hdr);
            tx.scratch.extend_from_slice(data);
            tx.stream.write_all(&tx.scratch)?;
        } else {
            tx.stream.write_all(&hdr)?;
            tx.stream.write_all(data)?;
        }
        Ok(())
    }

    fn drain_unexpected_payload(stream: &mut TcpStream, len: u64) {
        if len == 0 || len > MAX_DRAIN_BYTES {
            return;
        }
        let mut discard = [0u8; 8192];
        let mut rem = len as usize;
        while rem > 0 {
            let take = rem.min(discard.len());
            if stream.read_exact(&mut discard[..take]).is_err() {
                break;
            }
            rem -= take;
        }
    }

    fn read_framed(
        stream: &mut TcpStream,
        src: usize,
        expected_tag: u64,
        out: &mut [u8],
        idle_wait: bool,
    ) -> Result<()> {
        if idle_wait {
            stream.set_read_timeout(None)?;
        }
        let mut hdr = [0u8; 16];
        let hdr_res = stream.read_exact(&mut hdr);
        if idle_wait {
            let _ = stream.set_read_timeout(Some(dist_io_timeout()));
        }
        hdr_res?;
        let got_tag = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
        let got_len = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        if got_tag != expected_tag {
            Self::drain_unexpected_payload(stream, got_len);
            return Err(DistError::Protocol(format!(
                "tcp tag mismatch from peer {src}: expected 0x{expected_tag:X}, got 0x{got_tag:X}"
            )));
        }
        if got_len != out.len() as u64 {
            Self::drain_unexpected_payload(stream, got_len);
            return Err(DistError::Protocol(format!(
                "tcp frame length mismatch from peer {src} (tag 0x{expected_tag:X}): expected {}, got {got_len}",
                out.len()
            )));
        }
        if !out.is_empty() {
            stream.read_exact(out)?;
        }
        Ok(())
    }

    fn read_framed_alloc(
        stream: &mut TcpStream,
        src: usize,
        expected_tag: u64,
        max_len: usize,
        idle_wait: bool,
    ) -> Result<Vec<u8>> {
        if idle_wait {
            stream.set_read_timeout(None)?;
        }
        let mut hdr = [0u8; 16];
        let hdr_res = stream.read_exact(&mut hdr);
        if idle_wait {
            let _ = stream.set_read_timeout(Some(dist_io_timeout()));
        }
        hdr_res?;
        let got_tag = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
        let got_len = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        if got_tag != expected_tag {
            Self::drain_unexpected_payload(stream, got_len);
            return Err(DistError::Protocol(format!(
                "tcp tag mismatch from peer {src}: expected 0x{expected_tag:X}, got 0x{got_tag:X}"
            )));
        }
        let len = usize::try_from(got_len).map_err(|_| {
            DistError::Protocol(format!("tcp frame length {got_len} overflows usize"))
        })?;
        if len > max_len {
            Self::drain_unexpected_payload(stream, got_len);
            return Err(DistError::Protocol(format!(
                "tcp frame length {len} exceeds max {max_len}"
            )));
        }
        let mut out = vec![0u8; len];
        if len > 0 {
            stream.read_exact(&mut out)?;
        }
        Ok(out)
    }

    fn fill_tx_jobs(
        data: &[u8],
        k: usize,
        tag: u64,
        peer_rank: usize,
        jobs: &mut [StripeSliceJob; 8],
    ) {
        let chunk_sz = data.len().div_ceil(k);
        for (idx, job) in jobs.iter_mut().enumerate().take(k) {
            let start = idx * chunk_sz;
            let chunk = if start < data.len() {
                &data[start..(start + chunk_sz).min(data.len())]
            } else {
                &[]
            };
            *job = StripeSliceJob {
                ptr: chunk.as_ptr() as usize,
                len: chunk.len(),
                tag,
                peer_rank,
                idle_wait: false,
            };
        }
    }

    fn fill_rx_jobs(
        out: &mut [u8],
        k: usize,
        tag: u64,
        peer_rank: usize,
        idle_wait: bool,
        jobs: &mut [StripeSliceJob; 8],
    ) {
        let chunk_sz = out.len().div_ceil(k);
        let fallback_ptr = out.as_mut_ptr() as usize;
        let mut r_idx = 0usize;
        for chunk in out.chunks_mut(chunk_sz) {
            jobs[r_idx] = StripeSliceJob {
                ptr: chunk.as_mut_ptr() as usize,
                len: chunk.len(),
                tag,
                peer_rank,
                idle_wait,
            };
            r_idx += 1;
        }
        for job in &mut jobs[r_idx..k] {
            *job = StripeSliceJob {
                ptr: fallback_ptr,
                len: 0,
                tag,
                peer_rank,
                idle_wait,
            };
        }
    }

    fn peer_send_tagged_chunk(ch: &PeerChannel, dst: usize, tag: u64, data: &[u8]) -> Result<()> {
        if data.len() < STRIPE_THRESHOLD || ch.tx_pool.is_none() {
            let mut tx = ch
                .primary
                .tx
                .lock()
                .map_err(|_| DistError::Protocol("tcp peer tx mutex poisoned".into()))?;
            return Self::write_framed(&mut tx, tag, data);
        }

        let k = ch.stream_count();
        let mut jobs = [StripeSliceJob::default(); 8];
        Self::fill_tx_jobs(data, k, tag, dst, &mut jobs);
        let pool = ch.tx_pool.as_ref().expect("checked");
        // SAFETY: `guard.finish()` waits until all stripe TX workers finish reading `data`.
        let guard = unsafe { pool.start(&jobs[..k])? };
        guard.finish()
    }

    pub(crate) fn peer_send_tagged(&self, dst: usize, tag: u64, data: &[u8]) -> Result<()> {
        let ch = self.peer_channel(dst)?;
        if data.len() > STRIPE_CHUNK_BYTES && ch.tx_pool.is_some() {
            for chunk in data.chunks(STRIPE_CHUNK_BYTES) {
                Self::peer_send_tagged_chunk(ch, dst, tag, chunk)?;
            }
            return Ok(());
        }
        Self::peer_send_tagged_chunk(ch, dst, tag, data)
    }

    pub(crate) fn peer_recv_tagged(
        &self,
        src: usize,
        expected_tag: u64,
        out: &mut [u8],
    ) -> Result<()> {
        self.peer_recv_tagged_opt_timeout(src, expected_tag, out, false)
    }

    fn peer_recv_tagged_chunk(
        ch: &PeerChannel,
        src: usize,
        expected_tag: u64,
        out: &mut [u8],
        idle_wait: bool,
    ) -> Result<()> {
        if out.len() < STRIPE_THRESHOLD || ch.rx_pool.is_none() {
            let mut s = ch
                .primary
                .rx
                .lock()
                .map_err(|_| DistError::Protocol("tcp peer rx mutex poisoned".into()))?;
            return Self::read_framed(&mut s, src, expected_tag, out, idle_wait);
        }

        let k = ch.stream_count();
        let mut jobs = [StripeSliceJob::default(); 8];
        Self::fill_rx_jobs(out, k, expected_tag, src, idle_wait, &mut jobs);
        let pool = ch.rx_pool.as_ref().expect("checked");
        // SAFETY: `guard.finish()` waits until all stripe RX workers finish writing disjoint `out` chunks.
        let guard = unsafe { pool.start(&jobs[..k])? };
        guard.finish()
    }

    fn peer_recv_tagged_opt_timeout(
        &self,
        src: usize,
        expected_tag: u64,
        out: &mut [u8],
        idle_wait: bool,
    ) -> Result<()> {
        let ch = self.peer_channel(src)?;
        if out.len() > STRIPE_CHUNK_BYTES && ch.rx_pool.is_some() {
            for (idx, chunk) in out.chunks_mut(STRIPE_CHUNK_BYTES).enumerate() {
                Self::peer_recv_tagged_chunk(ch, src, expected_tag, chunk, idle_wait && idx == 0)?;
            }
            return Ok(());
        }
        Self::peer_recv_tagged_chunk(ch, src, expected_tag, out, idle_wait)
    }

    fn peer_exchange_tagged_chunk(
        ch: &PeerChannel,
        peer: usize,
        tag: u64,
        send: &[u8],
        recv: &mut [u8],
    ) -> Result<()> {
        if send.len() <= COALESCE_WRITE_LIMIT && recv.len() <= COALESCE_WRITE_LIMIT {
            {
                let mut tx = ch
                    .primary
                    .tx
                    .lock()
                    .map_err(|_| DistError::Protocol("tcp peer tx mutex poisoned".into()))?;
                Self::write_framed(&mut tx, tag, send)?;
            }
            let mut rx = ch
                .primary
                .rx
                .lock()
                .map_err(|_| DistError::Protocol("tcp peer rx mutex poisoned".into()))?;
            return Self::read_framed(&mut rx, peer, tag, recv, false);
        }

        if send.len() < STRIPE_THRESHOLD
            || recv.len() < STRIPE_THRESHOLD
            || ch.tx_pool.is_none()
            || ch.rx_pool.is_none()
            || send.len() != recv.len()
        {
            return std::thread::scope(|scope| {
                let tx_handle = scope.spawn(|| -> Result<()> {
                    let mut tx =
                        ch.primary.tx.lock().map_err(|_| {
                            DistError::Protocol("tcp peer tx mutex poisoned".into())
                        })?;
                    Self::write_framed(&mut tx, tag, send)
                });
                let mut rx = ch
                    .primary
                    .rx
                    .lock()
                    .map_err(|_| DistError::Protocol("tcp peer rx mutex poisoned".into()))?;
                let rx_res = Self::read_framed(&mut rx, peer, tag, recv, false);
                let tx_res = tx_handle
                    .join()
                    .map_err(|_| DistError::Protocol("tcp tx thread panicked".into()))?;
                tx_res?;
                rx_res
            });
        }

        let k = ch.stream_count();
        let mut tx_jobs = [StripeSliceJob::default(); 8];
        let mut rx_jobs = [StripeSliceJob::default(); 8];
        Self::fill_tx_jobs(send, k, tag, peer, &mut tx_jobs);
        Self::fill_rx_jobs(recv, k, tag, peer, false, &mut rx_jobs);

        let tx_pool = ch.tx_pool.as_ref().expect("checked");
        let rx_pool = ch.rx_pool.as_ref().expect("checked");
        // SAFETY: `tx_guard` and `rx_guard` both finish before `send` and `recv` return or drop.
        let tx_guard = unsafe { tx_pool.start(&tx_jobs[..k])? };
        let rx_guard = unsafe { rx_pool.start(&rx_jobs[..k])? };
        let rx_res = rx_guard.finish();
        let tx_res = tx_guard.finish();
        tx_res?;
        rx_res
    }

    /// Full-duplex simultaneous exchange with a peer (`send` -> `tx`, `recv` <- `rx`).
    ///
    /// Small payloads (`<= 64 KiB`) send and receive sequentially in 1 RTT without waking workers;
    /// larger payloads run concurrently and stripe in `1 MiB` chunks across USB4-IP workers.
    pub(crate) fn peer_exchange_tagged(
        &self,
        peer: usize,
        tag: u64,
        send: &[u8],
        recv: &mut [u8],
    ) -> Result<()> {
        let ch = self.peer_channel(peer)?;
        if send.len() == recv.len()
            && send.len() > STRIPE_CHUNK_BYTES
            && ch.tx_pool.is_some()
            && ch.rx_pool.is_some()
        {
            for (sc, rc) in send
                .chunks(STRIPE_CHUNK_BYTES)
                .zip(recv.chunks_mut(STRIPE_CHUNK_BYTES))
            {
                Self::peer_exchange_tagged_chunk(ch, peer, tag, sc, rc)?;
            }
            return Ok(());
        }
        Self::peer_exchange_tagged_chunk(ch, peer, tag, send, recv)
    }
}

fn local_ip_toward(remote: &str) -> Option<String> {
    let s = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    s.connect(remote).ok()?;
    Some(s.local_addr().ok()?.ip().to_string())
}

fn connect_retry_timeout(addr: &str, timeout: Duration) -> Result<TcpStream> {
    let sa: SocketAddr = match addr.parse() {
        Ok(sa) => sa,
        Err(_) => addr
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| DistError::InvalidArg(format!("unresolvable tcp address {addr}")))?,
    };
    let deadline = Instant::now() + timeout;
    loop {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(DistError::Timeout(format!(
                "tcp connect to {addr} timed out"
            )));
        }
        match TcpStream::connect_timeout(&sa, rem) {
            Ok(s) => return Ok(s),
            Err(err) => {
                if Instant::now() >= deadline {
                    return Err(DistError::Timeout(format!(
                        "tcp connect to {addr} timed out: {err}"
                    )));
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }
}

fn establish_base_mesh(
    rank: usize,
    world_size: usize,
    listener: &TcpListener,
    all_peers: &[BootstrapPeer],
    ctrl: &crate::bootstrap::BootstrapCtrl,
    io_timeout: Duration,
    allow_forward_dial: bool,
) -> Result<Vec<Option<(TcpStream, bool)>>> {
    listener.set_nonblocking(true)?;
    let mut raw_peers: Vec<Option<(TcpStream, bool)>> = (0..world_size).map(|_| None).collect();
    let mut forward_ok = vec![0u8; world_size];

    // Phase 1: lower rank tries connecting to higher rank with a short timeout so
    // Windows Defender Firewall drops fail fast (~1.5s) and trigger reverse-dial fallback.
    if allow_forward_dial {
        for peer in all_peers {
            if peer.rank > rank
                && let Ok(mut s) =
                    connect_retry_timeout(&peer.tcp_addr, Duration::from_millis(1500))
            {
                s.set_nodelay(true)?;
                s.set_read_timeout(Some(io_timeout))?;
                s.set_write_timeout(Some(io_timeout))?;
                s.write_all(&(rank as u32).to_le_bytes())?;
                s.flush()?;
                raw_peers[peer.rank] = Some((s, true));
                forward_ok[peer.rank] = 1;
            }
        }
    }

    let all_fwd = ctrl.all_gather_bytes(&forward_ok)?;

    // Phase 2: higher rank reverse-dials any lower rank whose forward connect failed,
    // then every node accepts its remaining expected incoming edges.
    for lo in 0..rank {
        if all_fwd
            .get(lo)
            .and_then(|row| row.get(rank))
            .copied()
            .unwrap_or(0)
            == 0
        {
            let mut s = connect_retry_timeout(&all_peers[lo].tcp_addr, Duration::from_secs(10))?;
            s.set_nodelay(true)?;
            s.set_read_timeout(Some(io_timeout))?;
            s.set_write_timeout(Some(io_timeout))?;
            s.write_all(&(rank as u32).to_le_bytes())?;
            s.flush()?;
            raw_peers[lo] = Some((s, true));
        }
    }

    let expected_accepts = (0..rank)
        .filter(|&lo| {
            all_fwd
                .get(lo)
                .and_then(|row| row.get(rank))
                .copied()
                .unwrap_or(0)
                == 1
        })
        .count()
        + (rank + 1..world_size)
            .filter(|&hi| forward_ok[hi] == 0)
            .count();

    let accept_deadline = Instant::now() + io_timeout;
    let mut accepted = 0usize;
    while accepted < expected_accepts {
        let (mut s, peer_addr) = match listener.accept() {
            Ok(pair) => pair,
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                if Instant::now() >= accept_deadline {
                    return Err(DistError::Timeout(format!(
                        "tcp rank {rank} timed out waiting for {expected_accepts} peers (got {accepted})"
                    )));
                }
                std::thread::sleep(Duration::from_millis(10));
                continue;
            }
            Err(err) => return Err(err.into()),
        };
        s.set_nonblocking(false)?;
        s.set_nodelay(true)?;
        s.set_read_timeout(Some(Duration::from_secs(10)))?;
        let mut rb = [0u8; 4];
        if let Err(err) = s.read_exact(&mut rb) {
            eprintln!("[dubu-dist] ignoring invalid tcp probe from {peer_addr}: {err}");
            continue;
        }
        let peer_rank = u32::from_le_bytes(rb) as usize;
        if peer_rank >= world_size || peer_rank == rank || raw_peers[peer_rank].is_some() {
            eprintln!(
                "[dubu-dist] ignoring unexpected/duplicate tcp peer rank {peer_rank} from {peer_addr}"
            );
            continue;
        }
        s.set_read_timeout(Some(io_timeout))?;
        s.set_write_timeout(Some(io_timeout))?;
        raw_peers[peer_rank] = Some((s, false));
        accepted += 1;
    }

    Ok(raw_peers)
}

impl CommBackend for TcpComm {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn transport_name(&self) -> &'static str {
        self.transport_label
    }

    fn wire_dtype(&self) -> WireDType {
        self.wire
    }

    fn peer_capabilities(&self) -> &[NodeCapability] {
        &self.capabilities
    }

    fn peer_links(&self) -> &[PeerLinkInfo] {
        &self.peer_links
    }

    fn all_reduce_sum_f32(&self, data: &mut [f32]) -> Result<()> {
        let mut coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        let coll = &mut *coll;
        let t0 = Instant::now();
        let elem_sz = wire_elem_bytes(self.wire);
        let max_chunk = ALLREDUCE_CHUNK_ELEMS.min(data.len().max(1));
        if coll.send.len() < max_chunk * elem_sz {
            coll.send.resize(max_chunk * elem_sz, 0);
        }
        if coll.recv.len() < max_chunk * elem_sz {
            coll.recv.resize(max_chunk * elem_sz, 0);
        }
        if coll.acc.len() < max_chunk {
            coll.acc.resize(max_chunk, 0.0);
        }

        let mut tx = 0u64;
        let mut rx = 0u64;
        for chunk in data.chunks_mut(ALLREDUCE_CHUNK_ELEMS) {
            let cn = chunk.len();
            let bytes_len = cn * elem_sz;
            pack_and_round_wire_floats(
                chunk,
                self.wire,
                &mut coll.send[..bytes_len],
                &mut coll.acc[..cn],
            );
            for peer in 0..self.world_size {
                if peer == self.rank {
                    continue;
                }
                self.peer_exchange_tagged(
                    peer,
                    TCP_TAG_ALLREDUCE_SUM,
                    &coll.send[..bytes_len],
                    &mut coll.recv[..bytes_len],
                )?;
                add_wire_floats(&coll.recv[..bytes_len], self.wire, &mut coll.acc[..cn]);
                tx += bytes_len as u64;
                rx += bytes_len as u64;
            }
            chunk.copy_from_slice(&coll.acc[..cn]);
        }
        self.stats
            .record(true, tx, rx, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    fn all_reduce_argmax(&self, val: f32, idx: u32) -> Result<(f32, u32)> {
        let _coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        let t0 = Instant::now();
        let send = encode_argmax_pair(val, idx);
        let mut recv = [0u8; 8];
        let mut best_v = val;
        let mut best_i = idx;
        for peer in 0..self.world_size {
            if peer == self.rank {
                continue;
            }
            self.peer_exchange_tagged(peer, TCP_TAG_ALLREDUCE_ARGMAX, &send, &mut recv)?;
            reduce_argmax_pair(&recv, &mut best_v, &mut best_i);
        }
        let n_peers = (self.world_size - 1) as u64;
        self.stats.record(
            true,
            n_peers * 8,
            n_peers * 8,
            t0.elapsed().as_micros() as u64,
        );
        Ok((best_v, best_i))
    }

    fn all_reduce_argmax_batch(
        &self,
        vals: &[f32],
        idxs: &[u32],
        out: &mut [(f32, u32)],
    ) -> Result<()> {
        let n = validate_argmax_batch(vals, idxs, out)?;
        if n == 0 {
            return Ok(());
        }
        if n == 1 {
            out[0] = self.all_reduce_argmax(vals[0], idxs[0])?;
            return Ok(());
        }
        let mut coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        let coll = &mut *coll;
        let t0 = Instant::now();
        let bytes_len = n * 8;
        if coll.send.len() < bytes_len {
            coll.send.resize(bytes_len, 0);
        }
        if coll.recv.len() < bytes_len {
            coll.recv.resize(bytes_len, 0);
        }
        pack_argmax_batch(vals, idxs, out, &mut coll.send[..bytes_len]);
        for peer in 0..self.world_size {
            if peer == self.rank {
                continue;
            }
            self.peer_exchange_tagged(
                peer,
                TCP_TAG_ALLREDUCE_ARGMAX_BATCH,
                &coll.send[..bytes_len],
                &mut coll.recv[..bytes_len],
            )?;
            reduce_argmax_batch(&coll.recv[..bytes_len], out);
        }
        let n_peers = (self.world_size - 1) as u64;
        self.stats.record(
            true,
            n_peers * (bytes_len as u64),
            n_peers * (bytes_len as u64),
            t0.elapsed().as_micros() as u64,
        );
        Ok(())
    }

    fn all_gather_f32(&self, send: &[f32], recv: &mut [f32]) -> Result<()> {
        let n = send.len();
        if recv.len() != n * self.world_size {
            return Err(DistError::InvalidArg(
                "all_gather recv length mismatch".into(),
            ));
        }
        let mut coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        let coll = &mut *coll;
        let elem_sz = wire_elem_bytes(self.wire);
        let bytes_len = n * elem_sz;
        if coll.send.len() < bytes_len {
            coll.send.resize(bytes_len, 0);
        }
        if coll.recv.len() < bytes_len {
            coll.recv.resize(bytes_len, 0);
        }
        pack_wire_floats(send, self.wire, &mut coll.send[..bytes_len]);
        unpack_wire_floats(
            &coll.send[..bytes_len],
            self.wire,
            &mut recv[self.rank * n..(self.rank + 1) * n],
        );
        for peer in 0..self.world_size {
            if peer == self.rank {
                continue;
            }
            self.peer_exchange_tagged(
                peer,
                TCP_TAG_ALLGATHER,
                &coll.send[..bytes_len],
                &mut coll.recv[..bytes_len],
            )?;
            unpack_wire_floats(
                &coll.recv[..bytes_len],
                self.wire,
                &mut recv[peer * n..(peer + 1) * n],
            );
        }
        Ok(())
    }

    fn broadcast_bytes(&self, root: usize, buf: &mut [u8]) -> Result<()> {
        let _coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        if self.rank == root {
            for peer in 0..self.world_size {
                if peer != root {
                    self.peer_send_tagged(peer, TCP_TAG_BROADCAST, buf)?;
                }
            }
        } else {
            self.peer_recv_tagged(root, TCP_TAG_BROADCAST, buf)?;
        }
        Ok(())
    }

    fn broadcast_cmd_vec(&self, root: usize, data: Vec<u8>) -> Result<Vec<u8>> {
        if self.rank == root && data.len() > MAX_CMD_FRAME_BYTES {
            return Err(DistError::Protocol(format!(
                "command frame {} exceeds max {MAX_CMD_FRAME_BYTES}",
                data.len()
            )));
        }
        let _coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        if self.rank == root {
            for peer in 0..self.world_size {
                if peer != root {
                    let ch = self.peer_channel(peer)?;
                    let mut tx =
                        ch.primary.tx.lock().map_err(|_| {
                            DistError::Protocol("tcp peer tx mutex poisoned".into())
                        })?;
                    Self::write_framed(&mut tx, TCP_TAG_CMD_FRAME, &data)?;
                }
            }
            Ok(data)
        } else {
            let ch = self.peer_channel(root)?;
            let mut rx = ch
                .primary
                .rx
                .lock()
                .map_err(|_| DistError::Protocol("tcp peer rx mutex poisoned".into()))?;
            Self::read_framed_alloc(&mut rx, root, TCP_TAG_CMD_FRAME, MAX_CMD_FRAME_BYTES, true)
        }
    }

    fn send_bytes(&self, dst_rank: usize, tag: u64, data: &[u8]) -> Result<()> {
        let t0 = Instant::now();
        self.peer_send_tagged(dst_rank, tag, data)?;
        self.stats
            .record(false, data.len() as u64, 0, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    fn recv_bytes(&self, src_rank: usize, tag: u64, buf: &mut [u8]) -> Result<()> {
        let t0 = Instant::now();
        self.peer_recv_tagged(src_rank, tag, buf)?;
        self.stats
            .record(false, 0, buf.len() as u64, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    fn barrier(&self) -> Result<()> {
        let _coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        let b = [0x5Au8; 1];
        if self.rank == 0 {
            let mut ack = [0u8; 1];
            for peer in 1..self.world_size {
                self.peer_recv_tagged(peer, TCP_TAG_BARRIER, &mut ack)?;
                if ack[0] != 0x5A {
                    return Err(DistError::Protocol(format!(
                        "unexpected tcp barrier ack 0x{:02X} from peer {peer}",
                        ack[0]
                    )));
                }
            }
            for peer in 1..self.world_size {
                self.peer_send_tagged(peer, TCP_TAG_BARRIER, &b)?;
            }
        } else {
            let mut ack = [0u8; 1];
            self.peer_send_tagged(0, TCP_TAG_BARRIER, &b)?;
            self.peer_recv_tagged(0, TCP_TAG_BARRIER, &mut ack)?;
            if ack[0] != 0x5A {
                return Err(DistError::Protocol(format!(
                    "unexpected tcp barrier ack 0x{:02X} from rank 0",
                    ack[0]
                )));
            }
        }
        Ok(())
    }

    fn exchange_peer_bytes(&self, send: &[u8], recv: &mut [u8]) -> Result<()> {
        if self.world_size != 2 {
            return Err(DistError::Unsupported(
                "exchange_peer_bytes requires world_size == 2".into(),
            ));
        }
        let _coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        let t0 = Instant::now();
        let peer = 1 - self.rank;
        self.peer_exchange_tagged(peer, TCP_TAG_ALLREDUCE_BF16_PEERS, send, recv)?;
        self.stats.record(
            true,
            send.len() as u64,
            recv.len() as u64,
            t0.elapsed().as_micros() as u64,
        );
        Ok(())
    }

    fn exchange_peer_bytes_in_place_recv(
        &self,
        send: &[u8],
        on_recv: &mut dyn FnMut(&[u8]),
    ) -> Result<()> {
        if self.world_size != 2 {
            return Err(DistError::Unsupported(
                "exchange_peer_bytes_in_place_recv requires world_size == 2".into(),
            ));
        }
        let mut coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        let t0 = Instant::now();
        let peer = 1 - self.rank;
        let nbytes = send.len();
        if coll.recv.len() < nbytes {
            coll.recv.resize(nbytes, 0);
        }
        self.peer_exchange_tagged(
            peer,
            TCP_TAG_ALLREDUCE_BF16_PEERS,
            send,
            &mut coll.recv[..nbytes],
        )?;
        self.stats.record(
            true,
            nbytes as u64,
            nbytes as u64,
            t0.elapsed().as_micros() as u64,
        );
        on_recv(&coll.recv[..nbytes]);
        Ok(())
    }

    fn exchange_all_peers_bf16_sum_in_place(
        &self,
        send_bf16: &[u8],
        on_peer_sum: &mut dyn FnMut(&[u8]),
    ) -> Result<()> {
        if send_bf16.is_empty() {
            on_peer_sum(&[]);
            return Ok(());
        }
        if !send_bf16.len().is_multiple_of(2) {
            return Err(DistError::InvalidArg(
                "exchange_all_peers_bf16_sum_in_place payload must be even length".into(),
            ));
        }
        if self.world_size == 2 {
            return self.exchange_peer_bytes_in_place_recv(send_bf16, on_peer_sum);
        }
        let mut coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        let coll = &mut *coll;
        let t0 = Instant::now();
        let nbytes = send_bf16.len();
        let n_peers = self.world_size.saturating_sub(1);
        if coll.peer_bufs.len() < n_peers {
            coll.peer_bufs.resize_with(n_peers, Vec::new);
        }
        let mut tx = 0u64;
        let mut rx = 0u64;
        let mut slot = 0usize;
        for peer in 0..self.world_size {
            if peer == self.rank {
                continue;
            }
            let rbuf = &mut coll.peer_bufs[slot];
            if rbuf.len() < nbytes {
                rbuf.resize(nbytes, 0);
            }
            self.peer_exchange_tagged(
                peer,
                TCP_TAG_ALLREDUCE_BF16_PEERS,
                send_bf16,
                &mut rbuf[..nbytes],
            )?;
            tx += nbytes as u64;
            rx += nbytes as u64;
            slot += 1;
        }
        self.stats
            .record(true, tx, rx, t0.elapsed().as_micros() as u64);
        if coll.sum_buf.len() < nbytes {
            coll.sum_buf.resize(nbytes, 0);
        }
        let slices: Vec<&[u8]> = coll.peer_bufs[..slot]
            .iter()
            .map(|v| &v[..nbytes])
            .collect();
        sum_bf16_slices_to_bf16(&slices, &mut coll.sum_buf[..nbytes]);
        on_peer_sum(&coll.sum_buf[..nbytes]);
        Ok(())
    }

    fn stats(&self) -> CommStats {
        self.stats.snapshot()
    }

    fn reset_stats(&self) {
        self.stats.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tcp_loopback_2node_allreduce_and_send_recv() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let addr = format!("127.0.0.1:{port}");

        let h0 = std::thread::spawn({
            let addr = addr.clone();
            move || {
                let c = TcpComm::connect(0, 2, &addr, WireDType::Bf16).unwrap();
                let mut v = vec![1.0f32, 2.0, 3.0, 4.0];
                c.all_reduce_sum_f32(&mut v).unwrap();
                c.send_bytes(1, 77, &[10, 20, 30]).unwrap();
                let mut b = [0u8; 4];
                if c.rank() == 0 {
                    b = [1, 2, 3, 4];
                }
                c.broadcast_bytes(0, &mut b).unwrap();
                c.barrier().unwrap();
                (v, b)
            }
        });
        let h1 = std::thread::spawn({
            let addr = addr.clone();
            move || {
                let c = TcpComm::connect(1, 2, &addr, WireDType::Bf16).unwrap();
                let mut v = vec![4.0f32, 3.0, 2.0, 1.0];
                c.all_reduce_sum_f32(&mut v).unwrap();
                let mut rx = [0u8; 3];
                c.recv_bytes(0, 77, &mut rx).unwrap();
                assert_eq!(rx, [10, 20, 30]);
                let mut b = [0u8; 4];
                c.broadcast_bytes(0, &mut b).unwrap();
                c.barrier().unwrap();
                (v, b)
            }
        });
        let (v0, b0) = h0.join().unwrap();
        let (v1, b1) = h1.join().unwrap();
        assert_eq!(v0, vec![5.0, 5.0, 5.0, 5.0]);
        assert_eq!(v1, vec![5.0, 5.0, 5.0, 5.0]);
        assert_eq!(b0, [1, 2, 3, 4]);
        assert_eq!(b1, [1, 2, 3, 4]);
    }

    #[test]
    fn tcp_multistream_striped_usb4_ip_loopback_large_exchange() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let addr = format!("127.0.0.1:{port}");

        // Force 4 stripes via explicit override on 127.0.0.1 and verify 1 MiB P2P + AllReduce + exchange_peer_bytes.
        let opts = TcpConnectOptions {
            allow_usb4_upgrade: true,
            require_usb4_ip: true,
            explicit_usb4_addr: Some("127.0.0.1".to_owned()),
        };

        let addr0 = addr.clone();
        let opts0 = opts.clone();
        let h0 = std::thread::spawn(move || {
            let c =
                TcpComm::connect_with_options(0, 2, &addr0, WireDType::F32, None, opts0).unwrap();
            assert_eq!(c.transport_name(), "usb4-ip");
            assert_eq!(c.peer_links().len(), 1);
            assert_eq!(c.peer_links()[0].stripes, 4);

            let send_p2p: Vec<u8> = (0..(1024 * 1024)).map(|i| (i % 251) as u8).collect();
            c.send_bytes(1, 0xABCD, &send_p2p).unwrap();

            let mut ex_send = vec![1.0f32; 128 * 1024]; // 512 KiB F32
            c.all_reduce_sum_f32(&mut ex_send).unwrap();
            assert!(ex_send.iter().all(|&x| (x - 3.0).abs() < 1e-6));

            let raw_send = vec![0xAAu8; 512 * 1024];
            let mut raw_recv = vec![0u8; 512 * 1024];
            c.exchange_peer_bytes(&raw_send, &mut raw_recv).unwrap();
            assert!(raw_recv.iter().all(|&b| b == 0x55));
            c.barrier().unwrap();
        });

        let h1 = std::thread::spawn(move || {
            let c = TcpComm::connect_with_options(1, 2, &addr, WireDType::F32, None, opts).unwrap();
            assert_eq!(c.transport_name(), "usb4-ip");
            assert_eq!(c.peer_links()[0].stripes, 4);

            let mut recv_p2p = vec![0u8; 1024 * 1024];
            c.recv_bytes(0, 0xABCD, &mut recv_p2p).unwrap();
            for (i, &b) in recv_p2p.iter().enumerate() {
                assert_eq!(b, (i % 251) as u8);
            }

            let mut ex_send = vec![2.0f32; 128 * 1024];
            c.all_reduce_sum_f32(&mut ex_send).unwrap();
            assert!(ex_send.iter().all(|&x| (x - 3.0).abs() < 1e-6));

            let raw_send = vec![0x55u8; 512 * 1024];
            let mut raw_recv = vec![0u8; 512 * 1024];
            c.exchange_peer_bytes(&raw_send, &mut raw_recv).unwrap();
            assert!(raw_recv.iter().all(|&b| b == 0xAA));
            c.barrier().unwrap();
        });

        h0.join().unwrap();
        h1.join().unwrap();
    }

    #[test]
    fn tcp_reverse_dial_fallback_when_forward_blocked() {
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let b_addr = probe.local_addr().unwrap().to_string();
        drop(probe);

        let handles: Vec<_> = (0..2usize)
            .map(|r| {
                let b_addr = b_addr.clone();
                std::thread::spawn(move || {
                    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                    let my_addr = listener.local_addr().unwrap().to_string();
                    let (all_peers, ctrl) = exchange_peers_with_ctrl(
                        r,
                        2,
                        &b_addr,
                        BootstrapPeer {
                            rank: r,
                            endpoint_handle: [0u8; 20],
                            mr_rkey: 0,
                            mr_len: 0,
                            tcp_addr: my_addr,
                            capability: None,
                        },
                    )
                    .unwrap();
                    let raw = establish_base_mesh(
                        r,
                        2,
                        &listener,
                        &all_peers,
                        &ctrl,
                        Duration::from_secs(10),
                        r != 0,
                    )
                    .unwrap();
                    let (mut s, i_dialed) = raw[1 - r]
                        .as_ref()
                        .map(|(s, d)| (s.try_clone().unwrap(), *d))
                        .unwrap();
                    assert_eq!(i_dialed, r == 1);
                    if r == 0 {
                        s.write_all(b"OK").unwrap();
                    } else {
                        let mut b = [0u8; 2];
                        s.read_exact(&mut b).unwrap();
                        assert_eq!(&b, b"OK");
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }
}
