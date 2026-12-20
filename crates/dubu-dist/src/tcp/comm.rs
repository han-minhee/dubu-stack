use crate::bootstrap::{BootstrapPeer, exchange_peers_with_ctrl};
use crate::net::{
    PeerLinkInfo, PeerLinkKind, discover_usb4_interfaces_with_override, is_link_local_ipv4,
    is_local_usb4_ip, tune_tcp_stream,
};
use crate::{
    AtomicCommStats, CommBackend, CommStats, DistError, MAX_CMD_FRAME_BYTES, NodeCapability,
    Result, WireDType, add_wire_floats, encode_argmax_pair, pack_and_round_wire_floats,
    pack_argmax_batch, pack_wire_floats, reduce_argmax_batch, reduce_argmax_pair,
    sum_bf16_slices_to_bf16, unpack_wire_floats, validate_argmax_batch, wire_elem_bytes,
};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[allow(unused_imports)]
use super::stripe_pool::*;
#[allow(unused_imports)]
use super::usb4_upgrade::*;
#[allow(unused_imports)]
use super::*;

pub(super) const TCP_TAG_ALLREDUCE_SUM: u64 = 0x7C90_0001;

pub(super) const TCP_TAG_ALLREDUCE_ARGMAX: u64 = 0x7C90_0002;

pub(super) const TCP_TAG_ALLREDUCE_ARGMAX_BATCH: u64 = 0x7C90_0003;

pub(super) const TCP_TAG_ALLGATHER: u64 = 0x7C90_0004;

pub(super) const TCP_TAG_BROADCAST: u64 = 0x7C90_0005;

pub(super) const TCP_TAG_BARRIER: u64 = 0x7C90_0006;

pub(super) const TCP_TAG_ALLREDUCE_BF16_PEERS: u64 = 0x7C90_0007;

pub(super) const TCP_TAG_CMD_FRAME: u64 = 0x7C90_0008;

pub(super) const USB4_STREAM_MAGIC: u32 = 0x5534_5354; // "U4ST"

pub(super) const STRIPE_NEG_MAGIC: u32 = 0x5354_5250; // "STRP"

pub(super) const COALESCE_WRITE_LIMIT: usize = 64 * 1024;

pub(super) const STRIPE_THRESHOLD: usize = 64 * 1024;

pub(super) const STRIPE_CHUNK_BYTES: usize = 1024 * 1024;

pub(super) const ALLREDUCE_CHUNK_ELEMS: usize = 524_288;

pub(super) const MAX_DRAIN_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Clone, Default)]
pub struct TcpConnectOptions {
    pub allow_usb4_upgrade: bool,
    pub require_usb4_ip: bool,
    pub explicit_usb4_addr: Option<String>,
}

pub(super) fn dist_io_timeout() -> Duration {
    let secs = std::env::var("DUBU_DIST_TIMEOUT_SECS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .map(|s| s.max(1))
        .unwrap_or(60);
    Duration::from_secs(secs)
}

pub(super) struct TxStreamState {
    pub(super) stream: TcpStream,
    pub(super) scratch: Vec<u8>,
}

pub(super) struct StreamPair {
    pub(super) tx: Mutex<TxStreamState>,
    pub(super) rx: Mutex<TcpStream>,
}

impl StreamPair {
    pub(super) fn from_stream(stream: TcpStream, high_speed: bool) -> Result<Self> {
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

    pub(super) fn write_framed(tx: &mut TxStreamState, tag: u64, data: &[u8]) -> Result<()> {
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

    pub(super) fn read_framed(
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

pub(super) fn local_ip_toward(remote: &str) -> Option<String> {
    let s = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    s.connect(remote).ok()?;
    Some(s.local_addr().ok()?.ip().to_string())
}

pub(super) fn connect_retry_timeout(addr: &str, timeout: Duration) -> Result<TcpStream> {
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

pub(super) fn establish_base_mesh(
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
