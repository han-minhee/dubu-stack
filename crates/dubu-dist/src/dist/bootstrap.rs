use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::dist::hetero::NodeCapability;
use crate::dist::{DistError, Result};

fn read_slice<'a>(buf: &'a [u8], off: usize, len: usize, what: &str) -> Result<&'a [u8]> {
    let end = off
        .checked_add(len)
        .ok_or_else(|| DistError::Protocol(format!("{what} offset overflow")))?;
    buf.get(off..end)
        .ok_or_else(|| DistError::Protocol(format!("{what} truncated")))
}

fn read_u32_le(buf: &[u8], off: usize, what: &str) -> Result<u32> {
    let bytes = read_slice(buf, off, 4, what)?;
    let arr: [u8; 4] = bytes
        .try_into()
        .map_err(|_| DistError::Protocol(format!("{what} truncated")))?;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64_le(buf: &[u8], off: usize, what: &str) -> Result<u64> {
    let bytes = read_slice(buf, off, 8, what)?;
    let arr: [u8; 8] = bytes
        .try_into()
        .map_err(|_| DistError::Protocol(format!("{what} truncated")))?;
    Ok(u64::from_le_bytes(arr))
}

fn resolve_unspecified_addr(addr: &str, replacement_ip: IpAddr) -> String {
    if let Ok(sa) = addr.parse::<SocketAddr>()
        && sa.ip().is_unspecified()
    {
        return SocketAddr::new(replacement_ip, sa.port()).to_string();
    }
    addr.to_owned()
}

/// Metadata exchanged during rank bootstrap.
#[derive(Debug, Clone)]
pub struct BootstrapPeer {
    pub rank: usize,
    pub endpoint_handle: [u8; 20],
    pub mr_rkey: u64,
    pub mr_len: u64,
    pub tcp_addr: String,
    pub capability: Option<NodeCapability>,
}

impl BootstrapPeer {
    pub fn encode(&self) -> Vec<u8> {
        let addr_bytes = self.tcp_addr.as_bytes();
        let cap_bytes = self
            .capability
            .as_ref()
            .and_then(|c| serde_json::to_vec(c).ok())
            .unwrap_or_default();
        let mut out =
            Vec::with_capacity(4 + 20 + 8 + 8 + 4 + addr_bytes.len() + 4 + cap_bytes.len());
        out.extend_from_slice(&(self.rank as u32).to_le_bytes());
        out.extend_from_slice(&self.endpoint_handle);
        out.extend_from_slice(&self.mr_rkey.to_le_bytes());
        out.extend_from_slice(&self.mr_len.to_le_bytes());
        out.extend_from_slice(&(addr_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(addr_bytes);
        out.extend_from_slice(&(cap_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&cap_bytes);
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<(Self, usize)> {
        if bytes.len() < 44 {
            return Err(DistError::Protocol("bootstrap peer truncated".into()));
        }
        let rank = read_u32_le(bytes, 0, "bootstrap rank")? as usize;
        let mut endpoint_handle = [0u8; 20];
        endpoint_handle.copy_from_slice(read_slice(bytes, 4, 20, "bootstrap endpoint handle")?);
        let mr_rkey = read_u64_le(bytes, 24, "bootstrap mr_rkey")?;
        let mr_len = read_u64_le(bytes, 32, "bootstrap mr_len")?;
        let addr_len = read_u32_le(bytes, 40, "bootstrap addr length")? as usize;
        let base_end = 44usize
            .checked_add(addr_len)
            .ok_or_else(|| DistError::Protocol("bootstrap addr offset overflow".into()))?;
        let addr_bytes = read_slice(bytes, 44, addr_len, "bootstrap addr")?;
        let tcp_addr = std::str::from_utf8(addr_bytes)
            .map_err(|e| DistError::Protocol(format!("invalid bootstrap utf8: {e}")))?
            .to_owned();
        let cap_len = read_u32_le(bytes, base_end, "bootstrap capability length")? as usize;
        let cap_off = base_end
            .checked_add(4)
            .ok_or_else(|| DistError::Protocol("bootstrap capability offset overflow".into()))?;
        let (capability, consumed) = if cap_len == 0 {
            (None, cap_off)
        } else {
            let cap_bytes = read_slice(bytes, cap_off, cap_len, "bootstrap capability")?;
            let cap_end = cap_off.checked_add(cap_len).ok_or_else(|| {
                DistError::Protocol("bootstrap capability offset overflow".into())
            })?;
            let cap: NodeCapability = serde_json::from_slice(cap_bytes)
                .map_err(|e| DistError::Protocol(format!("invalid capability json: {e}")))?;
            (Some(cap), cap_end)
        };
        Ok((
            Self {
                rank,
                endpoint_handle,
                mr_rkey,
                mr_len,
                tcp_addr,
                capability,
            },
            consumed,
        ))
    }
}

fn frame_len_u32(len: usize) -> Result<u32> {
    u32::try_from(len).map_err(|_| DistError::Protocol(format!("frame length {len} exceeds u32")))
}

fn write_frame(stream: &mut TcpStream, data: &[u8]) -> Result<()> {
    let len = frame_len_u32(data.len())?;
    stream.write_all(&len.to_le_bytes())?;
    stream.write_all(data)?;
    stream.flush()?;
    Ok(())
}

fn read_frame(stream: &mut TcpStream) -> Result<Vec<u8>> {
    let mut len_b = [0u8; 4];
    stream.read_exact(&mut len_b)?;
    let len = u32::from_le_bytes(len_b) as usize;
    if len > 16 * 1024 * 1024 {
        return Err(DistError::Protocol(format!("frame too large: {len}")));
    }
    let mut buf = vec![0u8; len];
    stream.read_exact(&mut buf)?;
    Ok(buf)
}

/// Persistent TCP control channels retained from bootstrap for long-timeout barriers.
pub struct BootstrapCtrl {
    rank: usize,
    world_size: usize,
    streams: Mutex<Vec<TcpStream>>,
}

fn decode_all_gather_payload(payload: &[u8], world_size: usize) -> Result<Vec<Vec<u8>>> {
    if payload.len() < 4 {
        return Err(DistError::Protocol(
            "truncated all_gather_bytes payload".into(),
        ));
    }
    let n = read_u32_le(payload, 0, "all_gather_bytes item count")? as usize;
    if n != world_size || n > (payload.len() - 4) / 4 {
        return Err(DistError::Protocol(format!(
            "invalid all_gather_bytes item count {n} for world_size {world_size} / payload {}",
            payload.len()
        )));
    }
    let mut off = 4usize;
    let mut items = Vec::with_capacity(n);
    for _ in 0..n {
        let len = read_u32_le(payload, off, "all_gather_bytes item")? as usize;
        off = off
            .checked_add(4)
            .ok_or_else(|| DistError::Protocol("all_gather_bytes offset overflow".into()))?;
        let data = read_slice(payload, off, len, "all_gather_bytes data")?;
        items.push(data.to_vec());
        off = off
            .checked_add(len)
            .ok_or_else(|| DistError::Protocol("all_gather_bytes offset overflow".into()))?;
    }
    Ok(items)
}

impl BootstrapCtrl {
    /// Synchronize all ranks over the retained bootstrap TCP sockets without short RDMA op timeouts.
    pub fn barrier(&self) -> Result<()> {
        let mut streams = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        let io_timeout = bootstrap_connect_timeout();
        let byte = [0xA5u8; 1];
        if self.rank == 0 {
            let mut ack = [0u8; 1];
            for stream in streams.iter_mut() {
                stream.set_read_timeout(Some(io_timeout))?;
                stream.read_exact(&mut ack)?;
                if ack[0] != 0xA5 {
                    return Err(DistError::Protocol(format!(
                        "unexpected bootstrap barrier ack byte 0x{:02X}",
                        ack[0]
                    )));
                }
            }
            for stream in streams.iter_mut() {
                stream.set_write_timeout(Some(io_timeout))?;
                stream.write_all(&byte)?;
                stream.flush()?;
            }
        } else if let Some(stream) = streams.first_mut() {
            stream.set_write_timeout(Some(io_timeout))?;
            stream.write_all(&byte)?;
            stream.flush()?;
            let mut resp = [0u8; 1];
            stream.set_read_timeout(Some(io_timeout))?;
            stream.read_exact(&mut resp)?;
            if resp[0] != 0xA5 {
                return Err(DistError::Protocol(format!(
                    "unexpected bootstrap barrier response byte 0x{:02X}",
                    resp[0]
                )));
            }
        }
        Ok(())
    }

    /// Gather a variable-length byte slice from every rank (`0..world_size`) over the retained
    /// bootstrap control sockets so ranks can coordinate firewall-resilient mesh setup.
    pub fn all_gather_bytes(&self, local: &[u8]) -> Result<Vec<Vec<u8>>> {
        let mut streams = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        let io_timeout = bootstrap_connect_timeout();
        if self.rank == 0 {
            let mut items = Vec::with_capacity(1 + streams.len());
            items.push(local.to_vec());
            for stream in streams.iter_mut() {
                stream.set_read_timeout(Some(io_timeout))?;
                let frame = read_frame(stream)?;
                stream.set_read_timeout(None)?;
                items.push(frame);
            }
            let mut payload = Vec::new();
            payload.extend_from_slice(&(items.len() as u32).to_le_bytes());
            for item in &items {
                payload.extend_from_slice(&(item.len() as u32).to_le_bytes());
                payload.extend_from_slice(item);
            }
            for stream in streams.iter_mut() {
                stream.set_write_timeout(Some(io_timeout))?;
                write_frame(stream, &payload)?;
                stream.set_write_timeout(None)?;
            }
            Ok(items)
        } else if let Some(stream) = streams.first_mut() {
            stream.set_write_timeout(Some(io_timeout))?;
            write_frame(stream, local)?;
            stream.set_write_timeout(None)?;
            stream.set_read_timeout(Some(io_timeout))?;
            let payload = read_frame(stream)?;
            stream.set_read_timeout(None)?;
            decode_all_gather_payload(&payload, self.world_size)
        } else {
            Ok(vec![local.to_vec()])
        }
    }
}

/// Exchange `BootstrapPeer` records across `0..world_size` using rank 0 as coordinator.
pub fn exchange_peers(
    rank: usize,
    world_size: usize,
    bootstrap_addr: &str,
    local: BootstrapPeer,
) -> Result<Vec<BootstrapPeer>> {
    exchange_peers_with_ctrl(rank, world_size, bootstrap_addr, local).map(|(peers, _)| peers)
}

fn bootstrap_connect_timeout() -> Duration {
    let secs = std::env::var("DUBU_BOOTSTRAP_TIMEOUT_SECS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .map(|s| s.max(1))
        .unwrap_or(180);
    Duration::from_secs(secs)
}

/// Exchange `BootstrapPeer` records and retain TCP control sockets for `BootstrapCtrl::barrier`.
pub fn exchange_peers_with_ctrl(
    rank: usize,
    world_size: usize,
    bootstrap_addr: &str,
    local: BootstrapPeer,
) -> Result<(Vec<BootstrapPeer>, BootstrapCtrl)> {
    let deadline = Instant::now() + bootstrap_connect_timeout();
    if rank == 0 {
        let listener = TcpListener::bind(bootstrap_addr)?;
        listener.set_nonblocking(true)?;
        let mut peers: Vec<Option<BootstrapPeer>> = vec![None; world_size];
        peers[0] = Some(local);
        let mut conn_slots: Vec<Option<TcpStream>> = (0..world_size).map(|_| None).collect();
        let mut accepted = 0usize;
        let expected = world_size.saturating_sub(1);

        while accepted < expected {
            let (mut stream, peer_addr) = match listener.accept() {
                Ok(pair) => pair,
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    if Instant::now() >= deadline {
                        return Err(DistError::Timeout(format!(
                            "bootstrap coordinator timed out waiting for {expected} peers (got {accepted})"
                        )));
                    }
                    std::thread::sleep(Duration::from_millis(10));
                    continue;
                }
                Err(err) => return Err(err.into()),
            };
            stream.set_nonblocking(false)?;
            stream.set_nodelay(true)?;
            stream.set_read_timeout(Some(Duration::from_secs(10)))?;
            let frame = match read_frame(&mut stream) {
                Ok(f) => f,
                Err(err) => {
                    eprintln!(
                        "[dubu-dist] ignoring invalid bootstrap probe from {peer_addr}: {err}"
                    );
                    continue;
                }
            };
            let mut peer = match BootstrapPeer::decode(&frame) {
                Ok((p, _)) => p,
                Err(err) => {
                    eprintln!(
                        "[dubu-dist] ignoring malformed bootstrap frame from {peer_addr}: {err}"
                    );
                    continue;
                }
            };
            stream.set_read_timeout(None)?;
            let peer_rank = peer.rank;
            if peer_rank == 0 || peer_rank >= world_size || peers[peer_rank].is_some() {
                eprintln!(
                    "[dubu-dist] ignoring duplicate/invalid bootstrap rank {peer_rank} from {peer_addr}"
                );
                continue;
            }
            peer.tcp_addr = resolve_unspecified_addr(&peer.tcp_addr, peer_addr.ip());
            peers[peer_rank] = Some(peer);
            conn_slots[peer_rank] = Some(stream);
            accepted += 1;
        }

        let mut conns: Vec<TcpStream> = conn_slots.into_iter().skip(1).flatten().collect();

        let ordered: Vec<BootstrapPeer> = peers
            .into_iter()
            .map(|p| p.ok_or_else(|| DistError::Protocol("missing peer".into())))
            .collect::<Result<Vec<_>>>()?;

        let encode_peer_list = |list: &[BootstrapPeer]| -> Vec<u8> {
            let mut payload = Vec::new();
            payload.extend_from_slice(&(list.len() as u32).to_le_bytes());
            for p in list {
                payload.extend_from_slice(&p.encode());
            }
            payload
        };

        let rank0_unspecified = ordered
            .first()
            .and_then(|p| p.tcp_addr.parse::<SocketAddr>().ok())
            .is_some_and(|sa| sa.ip().is_unspecified());
        let shared_payload = (!rank0_unspecified).then(|| encode_peer_list(&ordered));

        let write_timeout = deadline
            .saturating_duration_since(Instant::now())
            .max(Duration::from_secs(5));
        for stream in &mut conns {
            stream.set_write_timeout(Some(write_timeout))?;
            if let Some(ref payload) = shared_payload {
                write_frame(stream, payload)?;
            } else {
                let mut per_peer = ordered.clone();
                if let Ok(local_sa) = stream.local_addr()
                    && let Some(p0) = per_peer.first_mut()
                {
                    p0.tcp_addr = resolve_unspecified_addr(&p0.tcp_addr, local_sa.ip());
                }
                let payload = encode_peer_list(&per_peer);
                write_frame(stream, &payload)?;
            }
            stream.set_write_timeout(None)?;
        }
        Ok((
            ordered,
            BootstrapCtrl {
                rank,
                world_size,
                streams: Mutex::new(conns),
            },
        ))
    } else {
        let mut stream = loop {
            match TcpStream::connect(bootstrap_addr) {
                Ok(s) => break s,
                Err(err) => {
                    if Instant::now() >= deadline {
                        return Err(DistError::Timeout(format!(
                            "rank {rank} failed to reach bootstrap {bootstrap_addr}: {err}"
                        )));
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
        };
        stream.set_nodelay(true)?;
        let io_timeout = deadline
            .saturating_duration_since(Instant::now())
            .max(Duration::from_secs(5));
        stream.set_read_timeout(Some(io_timeout))?;
        stream.set_write_timeout(Some(io_timeout))?;
        write_frame(&mut stream, &local.encode())?;
        let payload = read_frame(&mut stream)?;
        stream.set_read_timeout(None)?;
        stream.set_write_timeout(None)?;
        if payload.len() < 4 {
            return Err(DistError::Protocol("truncated peer list".into()));
        }
        let n = read_u32_le(&payload, 0, "peer list count")? as usize;
        if n != world_size {
            return Err(DistError::Protocol(format!(
                "world_size mismatch: expected {world_size}, got {n}"
            )));
        }
        let mut off = 4usize;
        let mut ordered = Vec::with_capacity(n);
        for _ in 0..n {
            let (p, used) = BootstrapPeer::decode(&payload[off..])?;
            off += used;
            ordered.push(p);
        }
        Ok((
            ordered,
            BootstrapCtrl {
                rank,
                world_size,
                streams: Mutex::new(vec![stream]),
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bootstrap_ctrl_barrier_2node() {
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap().to_string();
        drop(probe);

        let make_peer = |rank: usize| BootstrapPeer {
            rank,
            endpoint_handle: [rank as u8; 20],
            mr_rkey: rank as u64 + 1,
            mr_len: 1024,
            tcp_addr: String::new(),
            capability: None,
        };

        let addr0 = addr.clone();
        let t0 = std::thread::spawn(move || {
            let (peers, ctrl) = exchange_peers_with_ctrl(0, 2, &addr0, make_peer(0)).unwrap();
            assert_eq!(peers.len(), 2);
            std::thread::sleep(Duration::from_millis(20));
            ctrl.barrier().unwrap();
            ctrl.barrier().unwrap();
        });
        let t1 = std::thread::spawn(move || {
            let (peers, ctrl) = exchange_peers_with_ctrl(1, 2, &addr, make_peer(1)).unwrap();
            assert_eq!(peers.len(), 2);
            ctrl.barrier().unwrap();
            ctrl.barrier().unwrap();
        });
        t0.join().unwrap();
        t1.join().unwrap();
    }

    #[test]
    fn bootstrap_ignores_stray_tcp_probe() {
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap().to_string();
        drop(probe);

        let make_peer = |rank: usize| BootstrapPeer {
            rank,
            endpoint_handle: [rank as u8; 20],
            mr_rkey: rank as u64 + 1,
            mr_len: 1024,
            tcp_addr: String::new(),
            capability: None,
        };

        let addr0 = addr.clone();
        let addr_probe = addr.clone();
        let t0 = std::thread::spawn(move || {
            let (peers, ctrl) = exchange_peers_with_ctrl(0, 2, &addr0, make_peer(0)).unwrap();
            assert_eq!(peers.len(), 2);
            ctrl.barrier().unwrap();
        });
        let tp = std::thread::spawn(move || {
            for _ in 0..40 {
                if let Ok(mut s) = TcpStream::connect(&addr_probe) {
                    let _ = s.write_all(b"GET / HTTP/1.0\r\n\r\n");
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        });
        tp.join().unwrap();
        let t1 = std::thread::spawn(move || {
            let (peers, ctrl) = exchange_peers_with_ctrl(1, 2, &addr, make_peer(1)).unwrap();
            assert_eq!(peers.len(), 2);
            ctrl.barrier().unwrap();
        });
        t0.join().unwrap();
        t1.join().unwrap();
    }

    #[test]
    fn bootstrap_resolves_unspecified_bind_addr() {
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap().to_string();
        drop(probe);

        let make_peer = |rank: usize, tcp_addr: &str| BootstrapPeer {
            rank,
            endpoint_handle: [rank as u8; 20],
            mr_rkey: 0,
            mr_len: 0,
            tcp_addr: tcp_addr.to_owned(),
            capability: None,
        };

        let addr0 = addr.clone();
        let t0 = std::thread::spawn(move || {
            let (peers, ctrl) =
                exchange_peers_with_ctrl(0, 2, &addr0, make_peer(0, "0.0.0.0:45100")).unwrap();
            assert_eq!(peers[1].tcp_addr, "127.0.0.1:45101");
            ctrl.barrier().unwrap();
        });
        let t1 = std::thread::spawn(move || {
            let (peers, ctrl) =
                exchange_peers_with_ctrl(1, 2, &addr, make_peer(1, "0.0.0.0:45101")).unwrap();
            assert_eq!(peers[0].tcp_addr, "127.0.0.1:45100");
            ctrl.barrier().unwrap();
        });
        t0.join().unwrap();
        t1.join().unwrap();
    }

    #[test]
    fn bootstrap_ctrl_all_gather_3node() {
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap().to_string();
        drop(probe);

        let make_peer = |rank: usize| BootstrapPeer {
            rank,
            endpoint_handle: [rank as u8; 20],
            mr_rkey: 0,
            mr_len: 0,
            tcp_addr: format!("127.0.0.1:{}", 45200 + rank),
            capability: None,
        };

        let handles: Vec<_> = (0..3usize)
            .map(|r| {
                let addr = addr.clone();
                std::thread::spawn(move || {
                    let (_peers, ctrl) =
                        exchange_peers_with_ctrl(r, 3, &addr, make_peer(r)).unwrap();
                    let gathered = ctrl.all_gather_bytes(&[r as u8, 10 + r as u8]).unwrap();
                    assert_eq!(gathered, vec![vec![0, 10], vec![1, 11], vec![2, 12]]);
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn bootstrap_peer_round_trips_node_capability_usb4_fields() {
        let cap = NodeCapability {
            node_name: "win01".into(),
            device_name: "Adreno X2-90".into(),
            backend: "wgpu".into(),
            family: "QualcommAdreno".into(),
            allocatable_bytes: 28 * (1u64 << 30),
            bandwidth_gbs: 118.6,
            compute_tflops: 12.0,
            has_usb4_rdma: false,
            os: "windows".into(),
            arch: "aarch64".into(),
            has_usb4_ip: true,
            usb4_link_gbps: 20.0,
            usb4_addrs: vec![
                "169.254.126.174:49321".into(),
                "169.254.127.187:49322".into(),
            ],
        };
        let peer = BootstrapPeer {
            rank: 1,
            endpoint_handle: [7u8; 20],
            mr_rkey: 9,
            mr_len: 4096,
            tcp_addr: "169.254.126.174:40000".into(),
            capability: Some(cap.clone()),
        };
        let encoded = peer.encode();
        let (decoded, consumed) = BootstrapPeer::decode(&encoded).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded.rank, 1);
        assert_eq!(decoded.tcp_addr, peer.tcp_addr);
        let got = decoded.capability.unwrap();
        assert_eq!(got, cap);
        assert_eq!(got.os, "windows");
        assert_eq!(got.arch, "aarch64");
        assert!(got.has_usb4_ip);
        assert_eq!(got.usb4_link_gbps, 20.0);
        assert_eq!(got.usb4_addrs.len(), 2);
    }

    #[test]
    fn bootstrap_write_frame_rejects_length_above_u32_max() {
        assert_eq!(frame_len_u32(16).unwrap(), 16);
        if let Some(too_big) = (u32::MAX as usize).checked_add(1) {
            assert!(matches!(
                frame_len_u32(too_big),
                Err(DistError::Protocol(_))
            ));
        }
    }

    #[test]
    fn bootstrap_all_gather_rejects_oversized_item_count_before_alloc() {
        assert!(matches!(
            decode_all_gather_payload(&0xFFFF_FFFFu32.to_le_bytes(), 2),
            Err(DistError::Protocol(_))
        ));
        assert!(matches!(
            decode_all_gather_payload(&2u32.to_le_bytes(), 1),
            Err(DistError::Protocol(_))
        ));
        assert!(matches!(
            decode_all_gather_payload(&[], 2),
            Err(DistError::Protocol(_))
        ));
        let mut valid = Vec::new();
        valid.extend_from_slice(&2u32.to_le_bytes());
        valid.extend_from_slice(&1u32.to_le_bytes());
        valid.push(b'a');
        valid.extend_from_slice(&1u32.to_le_bytes());
        valid.push(b'b');
        assert_eq!(
            decode_all_gather_payload(&valid, 2).unwrap(),
            vec![b"a".to_vec(), b"b".to_vec()]
        );
    }

    #[test]
    fn bootstrap_peer_decode_rejects_truncated_and_overflowed_buffers() {
        assert!(matches!(
            BootstrapPeer::decode(&[]),
            Err(DistError::Protocol(_))
        ));
        assert!(matches!(
            BootstrapPeer::decode(&[0u8; 43]),
            Err(DistError::Protocol(_))
        ));

        let mut peer = vec![0u8; 44];
        peer[40..44].copy_from_slice(&10u32.to_le_bytes());
        assert!(matches!(
            BootstrapPeer::decode(&peer),
            Err(DistError::Protocol(_))
        ));

        let mut missing_cap_len = vec![0u8; 44];
        missing_cap_len[40..44].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            BootstrapPeer::decode(&missing_cap_len),
            Err(DistError::Protocol(_))
        ));

        let mut truncated_cap = vec![0u8; 48];
        truncated_cap[40..44].copy_from_slice(&0u32.to_le_bytes());
        truncated_cap[44..48].copy_from_slice(&16u32.to_le_bytes());
        assert!(matches!(
            BootstrapPeer::decode(&truncated_cap),
            Err(DistError::Protocol(_))
        ));

        let mut overflow_addr = vec![0u8; 44];
        overflow_addr[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            BootstrapPeer::decode(&overflow_addr),
            Err(DistError::Protocol(_))
        ));

        let mut truncated_item_len = Vec::new();
        truncated_item_len.extend_from_slice(&1u32.to_le_bytes());
        truncated_item_len.extend_from_slice(&[1, 2, 3]);
        assert!(matches!(
            decode_all_gather_payload(&truncated_item_len, 1),
            Err(DistError::Protocol(_))
        ));

        let mut truncated_item_data = Vec::new();
        truncated_item_data.extend_from_slice(&1u32.to_le_bytes());
        truncated_item_data.extend_from_slice(&8u32.to_le_bytes());
        truncated_item_data.extend_from_slice(b"ab");
        assert!(matches!(
            decode_all_gather_payload(&truncated_item_data, 1),
            Err(DistError::Protocol(_))
        ));
    }
}
