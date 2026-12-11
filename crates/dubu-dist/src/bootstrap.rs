use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::hetero::NodeCapability;
use crate::{DistError, Result};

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
        let rank = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        let mut endpoint_handle = [0u8; 20];
        endpoint_handle.copy_from_slice(&bytes[4..24]);
        let mr_rkey = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
        let mr_len = u64::from_le_bytes(bytes[32..40].try_into().unwrap());
        let addr_len = u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize;
        let base_end = 44 + addr_len;
        if bytes.len() < base_end {
            return Err(DistError::Protocol("bootstrap addr truncated".into()));
        }
        let tcp_addr = std::str::from_utf8(&bytes[44..base_end])
            .map_err(|e| DistError::Protocol(format!("invalid bootstrap utf8: {e}")))?
            .to_owned();
        let (capability, consumed) = if bytes.len() >= base_end + 4 {
            let cap_len =
                u32::from_le_bytes(bytes[base_end..base_end + 4].try_into().unwrap()) as usize;
            if cap_len == 0 {
                (None, base_end + 4)
            } else {
                let cap_end = base_end + 4 + cap_len;
                if bytes.len() < cap_end {
                    return Err(DistError::Protocol("bootstrap capability truncated".into()));
                }
                let cap: NodeCapability = serde_json::from_slice(&bytes[base_end + 4..cap_end])
                    .map_err(|e| DistError::Protocol(format!("invalid capability json: {e}")))?;
                (Some(cap), cap_end)
            }
        } else {
            (None, base_end)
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

fn write_frame(stream: &mut TcpStream, data: &[u8]) -> Result<()> {
    stream.write_all(&(data.len() as u32).to_le_bytes())?;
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
    streams: Mutex<Vec<TcpStream>>,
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
        let mut conns = Vec::with_capacity(world_size.saturating_sub(1));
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
            let peer = match BootstrapPeer::decode(&frame) {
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
            peers[peer_rank] = Some(peer);
            conns.push(stream);
            accepted += 1;
        }

        let ordered: Vec<BootstrapPeer> = peers
            .into_iter()
            .map(|p| p.ok_or_else(|| DistError::Protocol("missing peer".into())))
            .collect::<Result<Vec<_>>>()?;

        let mut payload = Vec::new();
        payload.extend_from_slice(&(ordered.len() as u32).to_le_bytes());
        for p in &ordered {
            payload.extend_from_slice(&p.encode());
        }
        let write_timeout = deadline
            .saturating_duration_since(Instant::now())
            .max(Duration::from_secs(5));
        for stream in &mut conns {
            stream.set_write_timeout(Some(write_timeout))?;
            write_frame(stream, &payload)?;
            stream.set_write_timeout(None)?;
        }
        Ok((
            ordered,
            BootstrapCtrl {
                rank,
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
        let n = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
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
}
