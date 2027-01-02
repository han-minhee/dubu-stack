use super::handshake::{establish_base_mesh, local_ip_toward};
use super::stripe_pool::*;
use super::usb4_upgrade::*;
use crate::dist::bootstrap::{BootstrapPeer, exchange_peers_with_ctrl};
use crate::dist::net::{
    PeerLinkInfo, PeerLinkKind, Usb4Interface, discover_usb4_interfaces_with_override,
    is_link_local_ipv4, is_local_usb4_ip, tune_tcp_stream,
};
use crate::dist::{AtomicCommStats, DistError, NodeCapability, Result, WireDType};
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::sync::Mutex;
use std::time::Duration;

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

fn read_slice<'a>(buf: &'a [u8], off: usize, len: usize, what: &str) -> Result<&'a [u8]> {
    let end = off
        .checked_add(len)
        .ok_or_else(|| DistError::Protocol(format!("{what} offset overflow")))?;
    buf.get(off..end)
        .ok_or_else(|| DistError::Protocol(format!("{what} truncated")))
}

fn read_u64_le(buf: &[u8], off: usize, what: &str) -> Result<u64> {
    let bytes = read_slice(buf, off, 8, what)?;
    let arr: [u8; 8] = bytes
        .try_into()
        .map_err(|_| DistError::Protocol(format!("{what} truncated")))?;
    Ok(u64::from_le_bytes(arr))
}

fn decode_frame_header(hdr: &[u8]) -> Result<(u64, u64)> {
    Ok((
        read_u64_le(hdr, 0, "tcp frame tag")?,
        read_u64_le(hdr, 8, "tcp frame length")?,
    ))
}
#[derive(Debug, Clone, Default)]
pub struct TcpConnectOptions {
    pub allow_usb4_upgrade: bool,
    pub require_usb4_ip: bool,
    pub explicit_usb4_addr: Option<String>,
}
/// Resolve the reported `link_speed_gbps` for an active USB4-IP primary stream.
///
/// Prefer the local USB4 interface that owns the *primary* stream's local address (after an
/// upgrade this differs from the initial bootstrap/base stream address). Fall back to a
/// matching link-local interface when the upgraded endpoint is link-local, then to the
/// highest-priority discovered interface.
pub(super) fn resolve_usb4_link_speed_gbps(
    primary_local_ip: Option<IpAddr>,
    primary_remote_ip: Option<IpAddr>,
    usb4_ifaces: &[Usb4Interface],
) -> f64 {
    if let Some(iface) = primary_local_ip.and_then(|ip| is_local_usb4_ip(ip, usb4_ifaces)) {
        return iface.link_speed_gbps;
    }
    let prefer_link_local = primary_local_ip.is_some_and(is_link_local_ipv4)
        || primary_remote_ip.is_some_and(is_link_local_ipv4);
    if prefer_link_local && let Some(iface) = usb4_ifaces.iter().find(|i| i.is_link_local) {
        return iface.link_speed_gbps;
    }
    usb4_ifaces
        .first()
        .map(|i| i.link_speed_gbps)
        .unwrap_or(20.0)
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
        let (mut raw_peers, relayed_peers) = establish_base_mesh(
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
            let (mut base_stream, i_dialed_base) = raw_peers
                .get_mut(peer_rank)
                .and_then(Option::take)
                .ok_or_else(|| {
                    DistError::Protocol(format!("missing base tcp stream for peer {peer_rank}"))
                })?;
            let is_relayed = relayed_peers[peer_rank];
            let peer_usb4_addrs = all_peers
                .get(peer_rank)
                .and_then(|p| p.capability.as_ref())
                .map(|c| c.usb4_addrs.as_slice())
                .unwrap_or(&[]);

            let local_ip = base_stream.local_addr().ok().map(|a| a.ip());
            let remote_ip = base_stream.peer_addr().ok().map(|a| a.ip());
            let local_base_usb4 =
                usb4_active && base_stream_is_usb4(local_ip, remote_ip, &usb4_ifaces);
            // Exchange each side's base-link classification so both peers agree whether to
            // enter USB4 upgrade negotiation (and so relayed legs are only USB4 when both
            // worker->hub legs are USB4).
            let peer_base_usb4 = {
                base_stream.set_read_timeout(Some(Duration::from_secs(10)))?;
                base_stream.set_write_timeout(Some(Duration::from_secs(10)))?;
                let mut peer_flag = [0u8; 1];
                let my_flag = [u8::from(local_base_usb4)];
                if rank < peer_rank {
                    base_stream.write_all(&my_flag)?;
                    base_stream.flush()?;
                    base_stream.read_exact(&mut peer_flag)?;
                } else {
                    base_stream.read_exact(&mut peer_flag)?;
                    base_stream.write_all(&my_flag)?;
                    base_stream.flush()?;
                }
                peer_flag[0] == 1
            };
            let base_already_usb4 = local_base_usb4 && peer_base_usb4;

            let upgraded = if usb4_active && !base_already_usb4 && !is_relayed {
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
            let primary_local_ip = primary_stream.local_addr().ok().map(|a| a.ip());
            let primary_remote_ip = primary_stream.peer_addr().ok().map(|a| a.ip());

            if opts.require_usb4_ip && !is_usb4_ip {
                return Err(DistError::Unsupported(format!(
                    "USB4-IP link could not be established between rank {rank} ({:?}) and peer {peer_rank} ({peer_usb4_addrs:?}); check the direct USB4 cable and allow dubu on Windows Firewall (Public/Private profiles) for the USB4NET adapter, or run macOS / a firewall-open node as rank 0",
                    usb4_ifaces
                        .iter()
                        .map(|i| format!("{}:{}", i.name, i.ipv4))
                        .collect::<Vec<_>>(),
                )));
            }

            let stripes = if is_relayed {
                // Keep relayed worker-to-worker edges on the single rank-0 spliced socket
                // rather than opening extra direct ports that are blocked by peer firewalls.
                Vec::new()
            } else {
                negotiate_and_open_stripes(
                    rank,
                    peer_rank,
                    &mut primary_stream,
                    i_dialed_primary,
                    is_usb4_ip,
                    &usb4_listeners,
                    &mut usb4_stash,
                )?
            };

            let local_addr_str = primary_stream
                .local_addr()
                .map(|a| a.to_string())
                .unwrap_or_default();
            let remote_addr_str = primary_stream
                .peer_addr()
                .map(|a| a.to_string())
                .unwrap_or_default();
            let link_speed_gbps = if is_usb4_ip {
                resolve_usb4_link_speed_gbps(primary_local_ip, primary_remote_ip, &usb4_ifaces)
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

    pub(super) fn peer_channel(&self, peer: usize) -> Result<&PeerChannel> {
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
        let (got_tag, got_len) = decode_frame_header(&hdr)?;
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

    pub(super) fn read_framed_alloc(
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
        let (got_tag, got_len) = decode_frame_header(&hdr)?;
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
        let Some(pool) = ch
            .tx_pool
            .as_ref()
            .filter(|_| data.len() >= STRIPE_THRESHOLD)
        else {
            let mut tx = ch
                .primary
                .tx
                .lock()
                .map_err(|_| DistError::Protocol("tcp peer tx mutex poisoned".into()))?;
            return Self::write_framed(&mut tx, tag, data);
        };

        let k = ch.stream_count();
        let mut jobs = [StripeSliceJob::default(); 8];
        Self::fill_tx_jobs(data, k, tag, dst, &mut jobs);
        // SAFETY: `guard.finish()` waits until all stripe TX workers finish reading `data`.
        let guard = unsafe { pool.start(&jobs[..k])? };
        guard.finish()
    }

    pub fn peer_send_tagged(&self, dst: usize, tag: u64, data: &[u8]) -> Result<()> {
        let ch = self.peer_channel(dst)?;
        if data.len() > STRIPE_CHUNK_BYTES && ch.tx_pool.is_some() {
            for chunk in data.chunks(STRIPE_CHUNK_BYTES) {
                Self::peer_send_tagged_chunk(ch, dst, tag, chunk)?;
            }
            return Ok(());
        }
        Self::peer_send_tagged_chunk(ch, dst, tag, data)
    }

    pub fn peer_recv_tagged(&self, src: usize, expected_tag: u64, out: &mut [u8]) -> Result<()> {
        self.peer_recv_tagged_opt_timeout(src, expected_tag, out, false)
    }

    fn peer_recv_tagged_chunk(
        ch: &PeerChannel,
        src: usize,
        expected_tag: u64,
        out: &mut [u8],
        idle_wait: bool,
    ) -> Result<()> {
        let Some(pool) = ch
            .rx_pool
            .as_ref()
            .filter(|_| out.len() >= STRIPE_THRESHOLD)
        else {
            let mut s = ch
                .primary
                .rx
                .lock()
                .map_err(|_| DistError::Protocol("tcp peer rx mutex poisoned".into()))?;
            return Self::read_framed(&mut s, src, expected_tag, out, idle_wait);
        };

        let k = ch.stream_count();
        let mut jobs = [StripeSliceJob::default(); 8];
        Self::fill_rx_jobs(out, k, expected_tag, src, idle_wait, &mut jobs);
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

        let Some((tx_pool, rx_pool)) = ch.tx_pool.as_ref().zip(ch.rx_pool.as_ref()).filter(|_| {
            send.len() >= STRIPE_THRESHOLD
                && recv.len() >= STRIPE_THRESHOLD
                && send.len() == recv.len()
        }) else {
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
        };

        let k = ch.stream_count();
        let mut tx_jobs = [StripeSliceJob::default(); 8];
        let mut rx_jobs = [StripeSliceJob::default(); 8];
        Self::fill_tx_jobs(send, k, tag, peer, &mut tx_jobs);
        Self::fill_rx_jobs(recv, k, tag, peer, false, &mut rx_jobs);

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
    pub fn peer_exchange_tagged(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_frame_header_validates_bounds() {
        assert!(matches!(
            decode_frame_header(&[]),
            Err(DistError::Protocol(_))
        ));
        assert!(matches!(
            decode_frame_header(&[0u8; 7]),
            Err(DistError::Protocol(_))
        ));
        assert!(matches!(
            decode_frame_header(&[0u8; 15]),
            Err(DistError::Protocol(_))
        ));
        assert!(matches!(
            read_slice(&[0u8; 16], usize::MAX, 8, "test"),
            Err(DistError::Protocol(_))
        ));

        let mut hdr = [0u8; 16];
        hdr[0..8].copy_from_slice(&TCP_TAG_ALLREDUCE_SUM.to_le_bytes());
        hdr[8..16].copy_from_slice(&4096u64.to_le_bytes());
        assert_eq!(
            decode_frame_header(&hdr).unwrap(),
            (TCP_TAG_ALLREDUCE_SUM, 4096)
        );
    }
}
