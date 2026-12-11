use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::bootstrap::{BootstrapPeer, exchange_peers};
use crate::{
    AtomicCommStats, CommBackend, CommStats, DistError, NodeCapability, Result, WireDType,
    add_wire_floats, argmax_better, pack_wire_floats, sum_bf16_slices_to_bf16, unpack_wire_floats,
    wire_elem_bytes,
};

const TCP_TAG_ALLREDUCE_SUM: u64 = 0x7C90_0001;
const TCP_TAG_ALLREDUCE_ARGMAX: u64 = 0x7C90_0002;
const TCP_TAG_ALLREDUCE_ARGMAX_BATCH: u64 = 0x7C90_0003;
const TCP_TAG_ALLGATHER: u64 = 0x7C90_0004;
const TCP_TAG_BROADCAST: u64 = 0x7C90_0005;
const TCP_TAG_BARRIER: u64 = 0x7C90_0006;
const TCP_TAG_ALLREDUCE_BF16_PEERS: u64 = 0x7C90_0007;

fn dist_io_timeout() -> Duration {
    let secs = std::env::var("DUBU_DIST_TIMEOUT_SECS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .map(|s| s.max(1))
        .unwrap_or(60);
    Duration::from_secs(secs)
}

struct PeerChannel {
    stream: Mutex<TcpStream>,
}

/// Full-mesh `TCP_NODELAY` fallback & baseline comparison backend.
pub struct TcpComm {
    rank: usize,
    world_size: usize,
    wire: WireDType,
    peers: Vec<Option<PeerChannel>>,
    capabilities: Vec<NodeCapability>,
    collective_lock: Mutex<()>,
    stats: AtomicCommStats,
}

impl TcpComm {
    pub fn connect(
        rank: usize,
        world_size: usize,
        bootstrap_addr: &str,
        wire: WireDType,
    ) -> Result<Self> {
        Self::connect_with_capability(rank, world_size, bootstrap_addr, wire, None)
    }

    pub fn connect_with_capability(
        rank: usize,
        world_size: usize,
        bootstrap_addr: &str,
        wire: WireDType,
        local_cap: Option<NodeCapability>,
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
            } else {
                // Determine advertised IP from local socket bound towards bootstrap when possible
                if rank == 0 {
                    addr.ip().to_string()
                } else {
                    local_ip_toward(bootstrap_addr).unwrap_or_else(|| "127.0.0.1".to_owned())
                }
            }
        } else {
            local_ip_toward(bootstrap_addr).unwrap_or_else(|| host_ip.to_owned())
        };

        let listener = TcpListener::bind(format!("{bind_ip}:0"))?;
        let local_port = listener.local_addr()?.port();
        let advertised = format!("{bind_ip}:{local_port}");

        let all_peers = exchange_peers(
            rank,
            world_size,
            bootstrap_addr,
            BootstrapPeer {
                rank,
                endpoint_handle: [0u8; 20],
                mr_rkey: 0,
                mr_len: 0,
                tcp_addr: advertised,
                capability: local_cap,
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

        let mut channels: Vec<Option<PeerChannel>> = (0..world_size).map(|_| None).collect();
        let io_timeout = dist_io_timeout();

        // Lower rank connects to higher rank; higher rank accepts from lower rank.
        for peer in &all_peers {
            if peer.rank > rank {
                let mut s = connect_retry(&peer.tcp_addr)?;
                s.set_nodelay(true)?;
                s.set_read_timeout(Some(io_timeout))?;
                s.set_write_timeout(Some(io_timeout))?;
                s.write_all(&(rank as u32).to_le_bytes())?;
                s.flush()?;
                channels[peer.rank] = Some(PeerChannel {
                    stream: Mutex::new(s),
                });
            }
        }
        if rank > 0 {
            listener.set_nonblocking(true)?;
            let accept_deadline = Instant::now() + io_timeout;
            let mut accepted = 0usize;
            while accepted < rank {
                let (mut s, peer_addr) = match listener.accept() {
                    Ok(pair) => pair,
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        if Instant::now() >= accept_deadline {
                            return Err(DistError::Timeout(format!(
                                "tcp rank {rank} timed out waiting for {rank} peers (got {accepted})"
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
                if peer_rank >= rank || peer_rank >= world_size || channels[peer_rank].is_some() {
                    eprintln!(
                        "[dubu-dist] ignoring unexpected/duplicate tcp peer rank {peer_rank} from {peer_addr}"
                    );
                    continue;
                }
                s.set_read_timeout(Some(io_timeout))?;
                s.set_write_timeout(Some(io_timeout))?;
                channels[peer_rank] = Some(PeerChannel {
                    stream: Mutex::new(s),
                });
                accepted += 1;
            }
        }

        Ok(Self {
            rank,
            world_size,
            wire,
            peers: channels,
            capabilities,
            collective_lock: Mutex::new(()),
            stats: AtomicCommStats::default(),
        })
    }

    fn peer_channel(&self, peer: usize) -> Result<&PeerChannel> {
        self.peers
            .get(peer)
            .and_then(|p| p.as_ref())
            .ok_or_else(|| DistError::InvalidArg(format!("no tcp peer {peer}")))
    }

    pub(crate) fn peer_send_tagged(&self, dst: usize, tag: u64, data: &[u8]) -> Result<()> {
        let ch = self.peer_channel(dst)?;
        let mut s = ch
            .stream
            .lock()
            .map_err(|_| DistError::Protocol("tcp peer mutex poisoned".into()))?;
        let mut hdr = [0u8; 16];
        hdr[0..8].copy_from_slice(&tag.to_le_bytes());
        hdr[8..16].copy_from_slice(&(data.len() as u64).to_le_bytes());
        s.write_all(&hdr)?;
        if !data.is_empty() {
            s.write_all(data)?;
        }
        s.flush()?;
        Ok(())
    }

    fn peer_recv_tagged_opt_timeout(
        &self,
        src: usize,
        expected_tag: u64,
        out: &mut [u8],
        idle_wait: bool,
    ) -> Result<()> {
        let ch = self.peer_channel(src)?;
        let mut s = ch
            .stream
            .lock()
            .map_err(|_| DistError::Protocol("tcp peer mutex poisoned".into()))?;
        if idle_wait {
            s.set_read_timeout(None)?;
        }
        let mut hdr = [0u8; 16];
        let hdr_res = s.read_exact(&mut hdr);
        if idle_wait {
            let _ = s.set_read_timeout(Some(dist_io_timeout()));
        }
        hdr_res?;
        let got_tag = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
        let got_len = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        if got_tag != expected_tag {
            return Err(DistError::Protocol(format!(
                "tcp tag mismatch from peer {src}: expected 0x{expected_tag:X}, got 0x{got_tag:X}"
            )));
        }
        if got_len != out.len() as u64 {
            return Err(DistError::Protocol(format!(
                "tcp frame length mismatch from peer {src} (tag 0x{expected_tag:X}): expected {}, got {got_len}",
                out.len()
            )));
        }
        if !out.is_empty() {
            s.read_exact(out)?;
        }
        Ok(())
    }

    pub(crate) fn peer_recv_tagged(
        &self,
        src: usize,
        expected_tag: u64,
        out: &mut [u8],
    ) -> Result<()> {
        self.peer_recv_tagged_opt_timeout(src, expected_tag, out, false)
    }

    /// Symmetric collective pre-flight: send our `[tag, len]` and read peer's `[tag, len]`
    /// before transmitting payload bytes so mismatches fail immediately on both ranks
    /// without leaving unread payload bytes or waiting for read timeout.
    fn peer_exchange_header(&self, peer: usize, tag: u64, len: usize) -> Result<()> {
        let ch = self.peer_channel(peer)?;
        let mut s = ch
            .stream
            .lock()
            .map_err(|_| DistError::Protocol("tcp peer mutex poisoned".into()))?;
        let mut hdr = [0u8; 16];
        hdr[0..8].copy_from_slice(&tag.to_le_bytes());
        hdr[8..16].copy_from_slice(&(len as u64).to_le_bytes());
        s.write_all(&hdr)?;
        s.flush()?;
        let mut peer_hdr = [0u8; 16];
        s.read_exact(&mut peer_hdr)?;
        let got_tag = u64::from_le_bytes(peer_hdr[0..8].try_into().unwrap());
        let got_len = u64::from_le_bytes(peer_hdr[8..16].try_into().unwrap());
        if got_tag != tag {
            return Err(DistError::Protocol(format!(
                "tcp collective tag mismatch with peer {peer}: expected 0x{tag:X}, got 0x{got_tag:X}"
            )));
        }
        if got_len != len as u64 {
            return Err(DistError::Protocol(format!(
                "tcp collective length mismatch with peer {peer} (tag 0x{tag:X}): expected {len}, got {got_len}"
            )));
        }
        Ok(())
    }
}

fn local_ip_toward(remote: &str) -> Option<String> {
    let s = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    s.connect(remote).ok()?;
    Some(s.local_addr().ok()?.ip().to_string())
}

fn connect_retry(addr: &str) -> Result<TcpStream> {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match TcpStream::connect(addr) {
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

impl CommBackend for TcpComm {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn transport_name(&self) -> &'static str {
        "tcp"
    }

    fn wire_dtype(&self) -> WireDType {
        self.wire
    }

    fn all_reduce_sum_f32(&self, data: &mut [f32]) -> Result<()> {
        let _coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        let t0 = Instant::now();
        let n = data.len();
        let elem_sz = wire_elem_bytes(self.wire);
        let bytes_len = n * elem_sz;
        let mut send_buf = vec![0u8; bytes_len];
        pack_wire_floats(data, self.wire, &mut send_buf);
        let mut acc = vec![0.0f32; n];
        unpack_wire_floats(&send_buf, self.wire, &mut acc);

        let mut recv_buf = vec![0u8; bytes_len];
        let mut tx = 0u64;
        let mut rx = 0u64;
        for peer in 0..self.world_size {
            if peer == self.rank {
                continue;
            }
            self.peer_exchange_header(peer, TCP_TAG_ALLREDUCE_SUM, bytes_len)?;
            if self.rank < peer {
                self.peer_send_tagged(peer, TCP_TAG_ALLREDUCE_SUM, &send_buf)?;
                self.peer_recv_tagged(peer, TCP_TAG_ALLREDUCE_SUM, &mut recv_buf)?;
            } else {
                self.peer_recv_tagged(peer, TCP_TAG_ALLREDUCE_SUM, &mut recv_buf)?;
                self.peer_send_tagged(peer, TCP_TAG_ALLREDUCE_SUM, &send_buf)?;
            }
            add_wire_floats(&recv_buf, self.wire, &mut acc);
            tx += bytes_len as u64;
            rx += bytes_len as u64;
        }
        data.copy_from_slice(&acc);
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
        let mut send = [0u8; 8];
        send[0..4].copy_from_slice(&val.to_le_bytes());
        send[4..8].copy_from_slice(&idx.to_le_bytes());
        let mut recv = [0u8; 8];
        let mut best_v = val;
        let mut best_i = idx;
        for peer in 0..self.world_size {
            if peer == self.rank {
                continue;
            }
            if self.rank < peer {
                self.peer_send_tagged(peer, TCP_TAG_ALLREDUCE_ARGMAX, &send)?;
                self.peer_recv_tagged(peer, TCP_TAG_ALLREDUCE_ARGMAX, &mut recv)?;
            } else {
                self.peer_recv_tagged(peer, TCP_TAG_ALLREDUCE_ARGMAX, &mut recv)?;
                self.peer_send_tagged(peer, TCP_TAG_ALLREDUCE_ARGMAX, &send)?;
            }
            let pv = f32::from_le_bytes(recv[0..4].try_into().unwrap());
            let pi = u32::from_le_bytes(recv[4..8].try_into().unwrap());
            if argmax_better(pv, pi, best_v, best_i) {
                best_v = pv;
                best_i = pi;
            }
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
        if vals.len() != idxs.len() || vals.len() != out.len() {
            return Err(DistError::InvalidArg(
                "all_reduce_argmax_batch slice length mismatch".into(),
            ));
        }
        let n = vals.len();
        if n == 0 {
            return Ok(());
        }
        if n == 1 {
            out[0] = self.all_reduce_argmax(vals[0], idxs[0])?;
            return Ok(());
        }
        let _coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        let t0 = Instant::now();
        let bytes_len = n * 8;
        let mut send = vec![0u8; bytes_len];
        let mut recv = vec![0u8; bytes_len];
        for i in 0..n {
            send[i * 8..i * 8 + 4].copy_from_slice(&vals[i].to_le_bytes());
            send[i * 8 + 4..i * 8 + 8].copy_from_slice(&idxs[i].to_le_bytes());
            out[i] = (vals[i], idxs[i]);
        }
        for peer in 0..self.world_size {
            if peer == self.rank {
                continue;
            }
            self.peer_exchange_header(peer, TCP_TAG_ALLREDUCE_ARGMAX_BATCH, bytes_len)?;
            if self.rank < peer {
                self.peer_send_tagged(peer, TCP_TAG_ALLREDUCE_ARGMAX_BATCH, &send)?;
                self.peer_recv_tagged(peer, TCP_TAG_ALLREDUCE_ARGMAX_BATCH, &mut recv)?;
            } else {
                self.peer_recv_tagged(peer, TCP_TAG_ALLREDUCE_ARGMAX_BATCH, &mut recv)?;
                self.peer_send_tagged(peer, TCP_TAG_ALLREDUCE_ARGMAX_BATCH, &send)?;
            }
            for i in 0..n {
                let pv = f32::from_le_bytes(recv[i * 8..i * 8 + 4].try_into().unwrap());
                let pi = u32::from_le_bytes(recv[i * 8 + 4..i * 8 + 8].try_into().unwrap());
                if argmax_better(pv, pi, out[i].0, out[i].1) {
                    out[i] = (pv, pi);
                }
            }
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
        let _coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        let elem_sz = wire_elem_bytes(self.wire);
        let bytes_len = n * elem_sz;
        let mut send_buf = vec![0u8; bytes_len];
        pack_wire_floats(send, self.wire, &mut send_buf);
        unpack_wire_floats(
            &send_buf,
            self.wire,
            &mut recv[self.rank * n..(self.rank + 1) * n],
        );
        let mut recv_buf = vec![0u8; bytes_len];
        for peer in 0..self.world_size {
            if peer == self.rank {
                continue;
            }
            self.peer_exchange_header(peer, TCP_TAG_ALLGATHER, bytes_len)?;
            if self.rank < peer {
                self.peer_send_tagged(peer, TCP_TAG_ALLGATHER, &send_buf)?;
                self.peer_recv_tagged(peer, TCP_TAG_ALLGATHER, &mut recv_buf)?;
            } else {
                self.peer_recv_tagged(peer, TCP_TAG_ALLGATHER, &mut recv_buf)?;
                self.peer_send_tagged(peer, TCP_TAG_ALLGATHER, &send_buf)?;
            }
            unpack_wire_floats(&recv_buf, self.wire, &mut recv[peer * n..(peer + 1) * n]);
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
        if self.rank == root {
            return self.broadcast_vec(root, data);
        }
        let _coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        let mut len_buf = [0u8; 8];
        self.peer_recv_tagged_opt_timeout(root, TCP_TAG_BROADCAST, &mut len_buf, true)?;
        let len_u64 = u64::from_le_bytes(len_buf);
        let len = usize::try_from(len_u64).map_err(|_| {
            DistError::Protocol(format!("command frame length {len_u64} overflows usize"))
        })?;
        const MAX_CMD_BYTES: usize = 64 * 1024 * 1024;
        if len > MAX_CMD_BYTES {
            return Err(DistError::Protocol(format!(
                "command frame too large: {len}"
            )));
        }
        let mut out = vec![0u8; len];
        if len > 0 {
            self.peer_recv_tagged(root, TCP_TAG_BROADCAST, &mut out)?;
        }
        Ok(out)
    }

    fn send_bytes(&self, dst_rank: usize, tag: u64, data: &[u8]) -> Result<()> {
        self.peer_send_tagged(dst_rank, tag, data)?;
        self.stats.record(false, data.len() as u64, 0, 0);
        Ok(())
    }

    fn recv_bytes(&self, src_rank: usize, tag: u64, buf: &mut [u8]) -> Result<()> {
        self.peer_recv_tagged(src_rank, tag, buf)?;
        self.stats.record(false, 0, buf.len() as u64, 0);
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
        let _coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        let t0 = Instant::now();
        let nbytes = send_bf16.len();
        let mut peer_bufs = Vec::with_capacity(self.world_size.saturating_sub(1));
        let mut tx = 0u64;
        let mut rx = 0u64;
        for peer in 0..self.world_size {
            if peer == self.rank {
                continue;
            }
            let mut rbuf = vec![0u8; nbytes];
            self.peer_exchange_header(peer, TCP_TAG_ALLREDUCE_BF16_PEERS, nbytes)?;
            if self.rank < peer {
                self.peer_send_tagged(peer, TCP_TAG_ALLREDUCE_BF16_PEERS, send_bf16)?;
                self.peer_recv_tagged(peer, TCP_TAG_ALLREDUCE_BF16_PEERS, &mut rbuf)?;
            } else {
                self.peer_recv_tagged(peer, TCP_TAG_ALLREDUCE_BF16_PEERS, &mut rbuf)?;
                self.peer_send_tagged(peer, TCP_TAG_ALLREDUCE_BF16_PEERS, send_bf16)?;
            }
            peer_bufs.push(rbuf);
            tx += nbytes as u64;
            rx += nbytes as u64;
        }
        self.stats
            .record(true, tx, rx, t0.elapsed().as_micros() as u64);
        if peer_bufs.len() == 1 {
            on_peer_sum(&peer_bufs[0]);
        } else {
            let mut sum_buf = vec![0u8; nbytes];
            let slices: Vec<&[u8]> = peer_bufs.iter().map(Vec::as_slice).collect();
            sum_bf16_slices_to_bf16(&slices, &mut sum_buf);
            on_peer_sum(&sum_buf);
        }
        Ok(())
    }

    fn stats(&self) -> CommStats {
        self.stats.snapshot()
    }

    fn reset_stats(&self) {
        self.stats.reset();
    }

    fn peer_capabilities(&self) -> &[NodeCapability] {
        &self.capabilities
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
}
