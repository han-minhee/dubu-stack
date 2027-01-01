use crate::dist::net::{
    PeerLinkInfo, Usb4Interface, default_stripe_count, is_link_local_ipv4, is_local_usb4_ip,
};
use crate::dist::{AtomicCommStats, DistError, NodeCapability, Result, WireDType};
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::comm::*;
use super::stripe_pool::*;

#[derive(Default)]
pub(super) struct CollectiveScratch {
    pub(super) send: Vec<u8>,
    pub(super) recv: Vec<u8>,
    pub(super) acc: Vec<f32>,
    pub(super) peer_bufs: Vec<Vec<u8>>,
    pub(super) sum_buf: Vec<u8>,
}

/// Full-mesh `TCP_NODELAY` & multi-stream USB4-IP communication backend.
pub struct TcpComm {
    pub(super) rank: usize,
    pub(super) world_size: usize,
    pub(super) wire: WireDType,
    pub(super) peers: Vec<Option<PeerChannel>>,
    pub(super) peer_links: Vec<PeerLinkInfo>,
    pub(super) capabilities: Vec<NodeCapability>,
    pub(super) transport_label: &'static str,
    pub(super) collective_lock: Mutex<CollectiveScratch>,
    pub(super) stats: AtomicCommStats,
}

pub(super) fn bind_usb4_listeners(
    ifaces: &[Usb4Interface],
) -> Vec<(TcpListener, Usb4Interface, SocketAddr)> {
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

pub(super) fn write_usb4_hello(
    stream: &mut TcpStream,
    my_rank: usize,
    stripe_idx: u32,
) -> Result<()> {
    let mut hello = [0u8; 12];
    hello[0..4].copy_from_slice(&USB4_STREAM_MAGIC.to_le_bytes());
    hello[4..8].copy_from_slice(&(my_rank as u32).to_le_bytes());
    hello[8..12].copy_from_slice(&stripe_idx.to_le_bytes());
    stream.write_all(&hello)?;
    stream.flush()?;
    Ok(())
}

/// Deduplicate and order candidate peer USB4 addresses so link-local (`169.254.x.x`)
/// direct P2P endpoints are always dialed before stale routable addresses.
pub(super) fn order_usb4_dial_addrs(addrs: &[String]) -> Vec<SocketAddr> {
    let mut out: Vec<SocketAddr> = Vec::new();
    for addr_str in addrs {
        let Ok(sa) = addr_str.trim().parse::<SocketAddr>() else {
            continue;
        };
        if !out.contains(&sa) {
            out.push(sa);
        }
    }
    // Stable partition: link-local first, preserving discovery order within each group.
    out.sort_by_key(|sa| u8::from(!is_link_local_ipv4(sa.ip())));
    out
}

/// Returns `true` when the established base stream already rides a local USB4 interface.
///
/// The both-endpoints-link-local fallback is only used when discovery found no USB4 interface
/// at all (e.g. `networksetup` failure); when an interface is present, a mismatched link-local
/// address such as Windows Wi-Fi/Bluetooth APIPA must not be mistaken for the USB4 link.
pub(super) fn base_stream_is_usb4(
    local_ip: Option<IpAddr>,
    remote_ip: Option<IpAddr>,
    usb4_ifaces: &[Usb4Interface],
) -> bool {
    local_ip.is_some_and(|ip| is_local_usb4_ip(ip, usb4_ifaces).is_some())
        || (usb4_ifaces.is_empty()
            && local_ip.is_some_and(is_link_local_ipv4)
            && remote_ip.is_some_and(is_link_local_ipv4))
}

pub(super) fn dial_usb4_addrs(
    addrs: &[String],
    my_rank: usize,
    stripe_idx: u32,
    timeout_per_addr: Duration,
) -> Option<TcpStream> {
    for sa in order_usb4_dial_addrs(addrs) {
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

pub(super) fn accept_usb4_stream(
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

pub(super) fn try_upgrade_to_usb4(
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
    if base_stream_is_usb4(local_ip, remote_ip, usb4_ifaces) {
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
    // Generous accept window: the dialer may try several peer USB4 addresses sequentially.
    let accept_timeout = Duration::from_millis(2500);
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

pub(super) fn negotiate_and_open_stripes(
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
                kind: crate::dist::net::Usb4LinkKind::EnvOverride,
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
